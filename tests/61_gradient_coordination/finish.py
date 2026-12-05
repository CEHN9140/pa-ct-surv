"""Replay all checkpoints, aggregate data/Adam gradients and paired predictions."""
import torch
from protocol import *
from network import Teacher
from metrics import scores,comparable,credit
from dataset import RadiomicsPaDataset


def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU checkpoint replay required')
    c,x,groups=inputs();rows=[];gradients=[];epochs=[];arrays=[];baseline=[];max_error=0.;checked=0
    for fold in range(5):
        assert (HERE/'completed'/f'fold_{fold}.json').exists()
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));data=RadiomicsPaDataset(c,x,tr);fused=[]
        for arm in ['A','B','C','D','P_only','CT_only']:
            root=HERE/'results'/arm/f'fold_{fold}';stored=json.loads((root/'completed.json').read_text())
            history=pd.read_csv(root/'epochs.csv');assert int(history.iloc[history.selection_cindex.argmax()].epoch)==stored['selected_epoch']
            epochs.append(history.assign(arm=arm,fold=fold))
            model=Teacher(x.shape[1],groups).cuda().eval().requires_grad_(False)
            model.load_state_dict(torch.load(HERE/'checkpoints'/arm/f'fold_{fold}/best_model.pth',map_location='cuda',weights_only=True))
            outputs=[('fused',0),('ct',1),('pa',2)] if arm in ['A','B','C','D'] else [('pa',2)] if arm=='P_only' else [('ct',1)]
            for split,ids in [('train',tr),('val',va)]:
                risks=[[],[],[]]
                with torch.no_grad():
                    for start in range(0,len(ids),32):
                        ii=ids[start:start+32];out=model(data.features[ii].cuda(),torch.stack([data.path_features[k] for k in ii]).cuda())
                        for k in range(3):risks[k].extend(out[k].cpu().numpy())
                ref=c.iloc[ids]
                for label,k in outputs:
                    source=root/label;original=pd.read_csv(source/f'{split}_predictions.csv',dtype={'case_id':str})
                    assert original.case_id.is_unique and set(original.case_id)==set(ref.case_id)
                    original=original.set_index('case_id').loc[ref.case_id];r=original.risk_score.to_numpy()
                    np.testing.assert_allclose(original['dfs.month'],ref.time);assert np.array_equal(original['dfs.status'],ref.event)
                    np.testing.assert_allclose(r,risks[k],atol=2e-5,rtol=2e-5);max_error=max(max_error,float(np.max(np.abs(r-risks[k]))));checked+=1
                    v=scores(r,ref,c.iloc[tr]);m=json.loads((source/'metrics.json').read_text())
                    assert abs(v['cindex']-m[f'{split}_cindex'])<1e-7
                    if split=='val':
                        for month in [36,60]:assert abs(v[f'auc_{month}m']-m[f'auc_{month}m'])<1e-7
                        if label=='fused':
                            fused.append(r)
                            if arm=='A':
                                old=pd.read_csv(ROOT/'tests/58_teacher_information_path/results/B'/f'fold_{fold}/val_predictions.csv',dtype={'case_id':str}).set_index('case_id').loc[ref.case_id].risk_score.to_numpy()
                                baseline.append(dict(fold=fold,max_risk_abs_difference=float(np.max(np.abs(old-r))),current_cindex=v['cindex'],source_cindex=scores(old,ref,c.iloc[tr])['cindex']))
                    rows.append(dict(arm=arm,fold=fold,output=label,split=split,selected_epoch=stored['selected_epoch'],
                        head_supervised=not(arm=='A' and label!='fused'),risk_sd=float(r.std()),cox_loss=m[f'{split}_loss'],**v))
            if arm in ['A','B','C','D']:
                g=pd.read_csv(HERE/'private/gradients'/arm/f'fold_{fold}.csv').assign(fold=fold)
                assert np.isfinite(g.select_dtypes(include='number')).all().all()
                if arm=='D':
                    # epsilon leaves a tiny analytical residual; test the formula, not exact zero.
                    expected=np.where(g.raw_dot<0,g.raw_dot*1e-12/(g.primary_norm**2+1e-12),g.raw_dot)
                    tolerance=1e-5*g.primary_norm*g.fused_norm+1e-10
                    assert (np.abs(g.post_dot-expected)<=tolerance).all(),'Projection formula tolerance check'
                g['selected_epoch']=stored['selected_epoch'];gradients.append(g)
            del model;torch.cuda.empty_cache()
        assert len(fused)==4;arrays.append((np.stack(fused),c.iloc[va]))
    table=pd.DataFrame(rows);table.to_csv(HERE/'model_by_fold.csv',index=False)
    keys=['cindex','EE_cindex','EC_cindex','auc_36m','auc_60m','risk_sd','cox_loss','selected_epoch']
    table.groupby(['arm','output','split','head_supervised'])[keys].mean().to_csv(HERE/'summary.csv')
    curves=pd.concat(epochs);curves.to_csv(HERE/'training_curves.csv',index=False)
    pd.DataFrame(baseline).to_csv(HERE/'baseline_reproduction.csv',index=False)
    isolation=[]
    for fold in range(5):
        for branch,arm,col in [('pa','P_only','val_pa_head_cindex'),('ct','CT_only','val_ct_head_cindex')]:
            a=curves[curves.arm.eq('C')&curves.fold.eq(fold)][['epoch',col]]
            b=curves[curves.arm.eq(arm)&curves.fold.eq(fold)][['epoch',col]]
            both=a.merge(b,on='epoch',suffixes=('_C','_independent'))
            isolation.append(dict(fold=fold,branch=branch,common_epochs=len(both),
                max_val_cindex_abs_difference=float((both[col+'_C']-both[col+'_independent']).abs().max())))
    pd.DataFrame(isolation).to_csv(HERE/'isolation_trajectory_audit.csv',index=False)
    g=pd.concat(gradients,ignore_index=True)
    g['combined_data_dot_primary']=np.where(g.arm.eq('A'),g.post_dot,g.primary_norm**2+g.post_dot)
    g['combined_data_conflict']=(g.combined_data_dot_primary < -1e-6*(g.primary_norm**2+g.primary_norm*g.fused_norm+1e-12)).astype(int)
    agg=['primary_norm','fused_norm','raw_cosine','post_cosine','raw_conflict','post_conflict','removed_norm',
         'actual_descent_cosine','actual_primary_ascent','displacement_norm','actual_primary_dot_displacement',
         'combined_data_dot_primary','combined_data_conflict']
    per_fold=g.groupby(['arm','fold','branch'])[agg].mean();per_fold['steps']=g.groupby(['arm','fold','branch']).size()
    per_fold.to_csv(HERE/'gradient_by_fold.csv')
    per_fold.groupby(['arm','branch']).mean().to_csv(HERE/'gradient_summary.csv')
    g.groupby(['arm','fold','epoch','branch'])[agg].mean().to_csv(HERE/'gradient_by_epoch.csv')
    g['phase']=np.where(g.epoch<=g.selected_epoch,'up_to_selected','after_selected')
    g.groupby(['arm','fold','branch','phase'])[agg].mean().to_csv(HERE/'gradient_phase_by_fold.csv')
    selected=g[g.epoch<=g.selected_epoch].groupby(['arm','fold','branch'])[agg].mean()
    selected.groupby(['arm','branch']).mean().to_csv(HERE/'gradient_selected_summary.csv')
    rng=np.random.default_rng(20261208);values={};point={};bootstrap=1000
    comparisons=[('B-A',0,1),('C-A',0,2),('D-A',0,3),('D-B',1,3),('D-C',2,3)]
    for risks,ref in arrays:
        i,j=comparable(ref.time.to_numpy(),ref.event.to_numpy());e=ref.event.to_numpy();v=np.stack([credit(r,i,j) for r in risks])
        counts=rng.multinomial(len(ref),np.full(len(ref),1/len(ref)),size=bootstrap)
        for label,mask in [('Overall',np.ones(len(i),bool)),('EE',e[j]>0),('EC',e[j]==0)]:
            weights=(counts[:,i[mask]]*counts[:,j[mask]]).astype(float);den=weights.sum(1);assert (den>0).all()
            for name,old,new in comparisons:
                d=v[new,mask]-v[old,mask];key=(name,label)
                values.setdefault(key,[]).append(weights@d/den);point.setdefault(key,[]).append(float(d.mean()))
    ci=[]
    for (name,label),data in values.items():
        distribution=np.stack(data).mean(0)
        ci.append(dict(contrast=name,stratum=label,delta_cindex=float(np.mean(point[(name,label)])),
                       ci95_lower=float(np.quantile(distribution,.025)),ci95_upper=float(np.quantile(distribution,.975)),bootstrap=bootstrap))
    paired=pd.DataFrame(ci);paired.to_csv(HERE/'paired_differences.csv',index=False)
    summary=pd.read_csv(HERE/'summary.csv');gs=pd.read_csv(HERE/'gradient_summary.csv')
    text='# Test61：梯度协调结果\n\n全部30次GPU新训练，无单模态权重初始化。A-D保持同一Test58-B融合函数；CT辅助头读取实际融合特征。\n\n'
    text+='## 风险预测\n\n'+summary.to_markdown(index=False,floatfmt='.6f')
    text+='\n\nA单模态头无监督，其数值不代表特征信息量；P_only/CT_only按各自指标选轮，教师按融合指标选轮，分支比较受选轮目标不同影响。\n'
    text+='\n## 梯度诊断（每fold的step均值再取五折均值）\n\n'+gs.to_markdown(index=False,floatfmt='.6f')
    text+='\n\nA的g_primary来自未训练头，不可直接与B/C/D的训练目标方向等同。raw为数据梯度、post为实际保留的融合梯度，actual为包含Adam动量与WD的实际位移。主表覆盖所有实际执行的epoch，包括最佳checkpoint之后的训练；另有gradient_selected_summary.csv与gradient_phase_by_fold.csv区分选中epoch之前/之后。actual_primary_ascent表示局部一阶内积不利，不代表实际损失或验证集一定上升。C的post为零是路由定义，D消除负向分量也是算法性质，并非性能收益证据。\n'
    text+='\n## 验证集配对区间\n\n'+paired.to_markdown(index=False,floatfmt='.6f')
    text+='\n\n原五折、单seed、Outer Val选轮，非Nested。区间条件于固定模型，不覆盖重训、选轮、多重比较。所有改变均作用于优化路由，本轮没有引入残差结构、对齐或新标签。\n'
    (HERE/'report.md').write_text(text)
    dump(HERE/'verification.json',dict(complete=True,device='cuda',new_teacher_fits=20,new_independent_reference_fits=10,
        checkpoints_replayed=30,prediction_sets_recomputed=checked,checkpoint_replay_max_abs_error=max_error,
        projection_formula_tolerance_verified=True,exact_fused_feature_readout_unit_test=True,
        same_checkpoint_eval=True,no_unimodal_weight_initialization=True,bootstrap=bootstrap,
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    print('PASS: 30 checkpoint replays, 140 prediction sets, gradient projection and metric audit',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);main()
