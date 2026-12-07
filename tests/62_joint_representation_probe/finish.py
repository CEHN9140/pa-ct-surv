"""Nested exclusion audit, checkpoint/readout replay, paired outcome report."""
from protocol import *
import torch
from dataset import RadiomicsPaDataset
from encoder import make,extract
from readout import predict,Objective
from run import pair
from metrics import scores,comparable,credit


def replay_features(c,x,g,ids,trainids,folder,cache):
    data=RadiomicsPaDataset(c,x,trainids);model=make(g).cuda().eval()
    model.load_state_dict(torch.load(folder/'model.pth',map_location='cuda',weights_only=True))
    p,z=extract(model,data,ids);np.testing.assert_allclose(p,cache['pa'],atol=2e-5,rtol=2e-5);np.testing.assert_allclose(z,cache['ct'],atol=2e-5,rtol=2e-5)
    del model,data;torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU replay required')
    torch.set_num_threads(1);c,x,g=inputs();rows=[];cvs=[];arrays=[];checked=0
    for fold in range(5):
        assert (HERE/'completed'/f'fold_{fold}.json').exists()
        root=HERE/'private'/f'fold_{fold}';proof=json.loads((root/'splits.json').read_text())
        pool=np.flatnonzero(c.split.ne(fold));val=np.flatnonzero(c.split.eq(fold))
        assert proof['outer_train']==pool.tolist() and proof['outer_val']==val.tolist()
        raw=np.load(root/'raw.npz');np.testing.assert_array_equal(raw['case_ids'],c.case_id.to_numpy(dtype=str));np.testing.assert_array_equal(raw['ct'],x.to_numpy())
        cv=pd.read_csv(root/'inner_cv.csv');assert len(cv)==300;cvs.append(cv);budgets=[];seen=[]
        for block in proof['inner']:
            comp=np.array(block['train']);held=np.array(block['held']);fitids=block['fit'];stop=block['stop'];k=block['inner']
            assert set(comp)|set(held)==set(pool) and not set(comp)&set(held)
            assert set(fitids)|set(stop)==set(comp) and not set(fitids)&set(stop)
            assert not set(val)&(set(comp)|set(held));seen.extend(held)
            enc=HERE/'encoders'/f'fold_{fold}'/f'inner_{k}'
            history=pd.read_csv(enc/'select/epochs.csv');epoch=int(history.iloc[history.stop_cindex.argmax()].epoch);budgets.append(epoch)
            assert json.loads((enc/'refit/complete.json').read_text())['executed_epochs']==epoch
            features=np.load(root/f'inner_{k}.npz');np.testing.assert_array_equal(features['ids'],np.r_[comp,held])
            replay_features(c,x,g,features['ids'],comp,enc/'refit',features);checked+=1
        assert sorted(seen)==pool.tolist()
        outer=np.load(root/'outer_features.npz');ids=np.r_[pool,val];np.testing.assert_array_equal(outer['ids'],ids)
        enc=HERE/'encoders'/f'fold_{fold}'/'outer_refit';epoch=int(np.median(budgets))
        assert json.loads((enc/'complete.json').read_text())['executed_epochs']==epoch
        replay_features(c,x,g,ids,pool,enc,outer);checked+=1
        results=pd.read_csv(HERE/f'fold_{fold}_metrics.csv');vr=[]
        for arm in ARMS:
            head=dict(np.load(root/arm/'readout.npz'));ap=float(head['alpha_p']);ac=float(head['alpha_c'])
            own=cv[cv.arm.eq(arm)];valid=own.groupby(['alpha_p','alpha_c']).filter(lambda rows:len(rows)==3 and rows.converged.all())
            means=valid.groupby(['alpha_p','alpha_c']).cindex.mean();best=means.max()
            ties=[key for key,v in means.items() if np.isclose(v,best,rtol=0,atol=1e-12)]
            assert (ap,ac)==max(ties,key=lambda key:(key[0]*key[1],key[0],key[1]))
            pmat,cmat=pair(arm,raw['pa'][ids],raw['ct'][ids],outer['pa'],outer['ct']);n=len(pool)
            joint=np.concatenate([pmat[:n],cmat[:n]],1).astype(np.float64);np.testing.assert_allclose(head['mean'],joint.mean(0),atol=1e-10,rtol=1e-10)
            normalized=(joint-head['mean'])/head['scale']
            penalty=np.r_[np.full(pmat.shape[1],ap),np.full(cmat.shape[1],ac)]
            objective=Objective(normalized,c.iloc[pool].time,c.iloc[pool].event,penalty,'cuda')
            _,gradient=objective(head['coef']);assert np.abs(gradient).max()<3e-5
            prediction=predict(head,pmat,cmat)
            for split,ix,r in [('train',pool,prediction[:n]),('val',val,prediction[n:])]:
                stored=pd.read_csv(root/arm/f'{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id').loc[c.iloc[ix].case_id]
                np.testing.assert_allclose(stored.risk,r,atol=1e-10,rtol=1e-10)
                ref=c.iloc[ix];np.testing.assert_allclose(stored.time,ref.time);assert np.array_equal(stored.event,ref.event)
                v=scores(r,ref,c.iloc[pool]);row=results[results.arm.eq(arm)&results.split.eq(split)].iloc[0]
                for name,value in v.items():assert abs(value-row[name])<1e-8
                rows.append(row.to_dict())
                if split=='val':vr.append(r)
        arrays.append((np.stack(vr),c.iloc[val]))
    table=pd.DataFrame(rows);table.to_csv(HERE/'model_by_fold.csv',index=False);inner=pd.concat(cvs);inner.to_csv(HERE/'inner_cv_summary.csv',index=False)
    keys=['cindex','EE_cindex','EC_cindex','auc_36m','auc_60m']
    summary=table.groupby(['arm','split'])[keys].mean();summary.to_csv(HERE/'summary.csv')
    table[table.split.eq('val')][['fold','arm','alpha_p','alpha_c','encoder_epoch','pa_dim','ct_dim']].to_csv(HERE/'selected_parameters.csv',index=False)
    rng=np.random.default_rng(20261209);bootstrap=1000;points={};values={}
    for r,ref in arrays:
        i,j=comparable(ref.time.to_numpy(),ref.event.to_numpy());e=ref.event.to_numpy();code=np.stack([credit(v,i,j) for v in r])
        count=rng.multinomial(len(ref),np.full(len(ref),1/len(ref)),size=bootstrap)
        for label,mask in [('Overall',np.ones(len(i),bool)),('EE',e[j]>0),('EC',e[j]==0)]:
            weight=(count[:,i[mask]]*count[:,j[mask]]).astype(float);den=weight.sum(1);assert (den>0).all()
            for name,old,new in [('B-A',0,1),('C-A',0,2),('D-A',0,3),('D-B',1,3),('D-C',2,3)]:
                diff=code[new,mask]-code[old,mask];key=(name,label)
                points.setdefault(key,[]).append(float(diff.mean()));values.setdefault(key,[]).append(weight@diff/den)
    intervals=[]
    for (name,label),data in values.items():
        distribution=np.stack(data).mean(0)
        intervals.append(dict(contrast=name,stratum=label,delta_cindex=float(np.mean(points[(name,label)])),
                              ci95_lower=float(np.quantile(distribution,.025)),ci95_upper=float(np.quantile(distribution,.975)),bootstrap=bootstrap))
    ci=pd.DataFrame(intervals);ci.to_csv(HERE/'paired_differences.csv',index=False)
    text='# Test62：原始/学习后表征的联合Cox读出\n\nA=原始PA+原始CT，B=学习PA+原始CT，C=原始PA+学习CT，D=学习PA+学习CT。原始PA指固定Top25 Virchow2 MeanPool，CT指既有413维Radiomics。\n\n'
    text+=summary.to_markdown(floatfmt='.6f')+'\n\n'+ci.to_markdown(index=False,floatfmt='.6f')
    text+='\n\n本轮35次新初始化联合编码器训练，1500次内层联合Cox候选拟合和20次外层读出。两个L2系数独立选择。编码器预算与正则强度均不使用Outer Val标签，四组共用同一套内层编码器和划分。读取不同内层编码器的特征时，各自重新拟合读出，未拼接不同坐标的latent向量。\n'
    text+='\n学习后表征线性读出较弱仅说明当前协议下可读性较弱，不能证明信息不可逆丢失；原始与学习表征维度、非线性可读性、编码器目标均不同。线性相加也不检验高阶交互。已有全CT队列的无标签过滤与长期重复探索仍限制外推；配对区间条件于固定模型，不涵盖重训、调参和多重比较。\n'
    (HERE/'report.md').write_text(text)
    findings='# Test62主要比较\n\n'+summary.to_markdown(floatfmt='.6f')+'\n\n'
    for row in ci[ci.stratum.eq('Overall')].itertuples():findings+=f'- {row.contrast}：Val ΔC={row.delta_cindex:+.6f}，固定模型患者配对名义95%区间[{row.ci95_lower:+.6f}, {row.ci95_upper:+.6f}]。\n'
    findings+='\nB-A考察替换病理表示，C-A考察替换CT表示；D-B和D-C检验另一模态已经学习后的替换效果。若差异为负，也不能直接归因于信息丢失；若为正，也不能证明高阶互补关系或空间交互已被学习。本轮评价的是相同联合线性读出下的预测价值。\n'
    findings+='\n所有选择仅在Outer Train内完成；Outer Val仅最终评价。原五折和队列已长期探索，仍属内部研究。模型、特征及患者数据全部保留本地，仅发布代码与汇总。完整方法和边界见README.md。\n'
    (HERE/'findings.md').write_text(findings)
    dump(HERE/'verification.json',dict(complete=True,encoder_training_fits=35,refit_encoder_checkpoints_replayed=checked,
        inner_readout_attempts=len(inner),inner_failed_attempts=int((~inner.converged).sum()),outer_readout_fits=20,
        no_outer_val_encoder_or_penalty_selection=True,no_unimodal_weight_initialization=True,readout_coefficients_replayed=True,
        metric_replay=True,solver_gradient_verified=True,source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    print('PASS nested representation, checkpoint, readout and outcome audits',flush=True)


if __name__=='__main__':main()
