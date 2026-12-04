"""Verify OOF exclusion/calibration and paired four-arm outcomes before publication."""
import torch
from sklearn.preprocessing import StandardScaler
from protocol import *
from metrics import scores,comparable,credit
from references import predict
from model.abmil_cox import ABMIL
from model.radiomics import DeepSurv
from dataset import RadiomicsPaDataset
from network import build_teacher


def audit_references(fold,c,x):
    if not torch.cuda.is_available():raise RuntimeError('GPU reference checkpoint replay required')
    pool=np.flatnonzero(c.split.ne(fold));outer=np.flatnonzero(c.split.eq(fold))
    private=HERE/'private/references';f=np.load(private/f'fold_{fold}.npz')
    proof=json.loads((private/f'fold_{fold}_splits.json').read_text())
    assert proof['outer_train']==pool.tolist() and proof['outer_val']==outer.tolist()
    assert np.array_equal(f['case_ids'],c.case_id.to_numpy(dtype=str))
    risks=f['risks'];parts=f['parts'];assert np.isnan(risks[outer]).all() and (parts[outer]==-1).all()
    assert np.isfinite(risks[pool]).all()
    data=RadiomicsPaDataset(c,x,pool);seen=[];max_error=0.
    for block in proof['parts']:
        k=block['inner'];comp=np.array(block['refit']);held=np.array(block['held']);fit=block['fit'];stop=block['stop']
        assert set(comp)|set(held)==set(pool) and not(set(comp)&set(held))
        assert set(fit)|set(stop)==set(comp) and not(set(fit)&set(stop))
        assert not(set(outer)&(set(comp)|set(held))) and np.array_equal(np.flatnonzero(parts==k),held)
        seen.extend(held)
        for column,kind in enumerate(['pa','ct']):
            dest=HERE/'reference_models'/f'fold_{fold}'/f'inner_{k}'/kind
            cfg=json.loads((dest/'calibration.json').read_text())
            history=pd.read_csv(dest/'select/epochs.csv');assert int(history.iloc[history.stop_cindex.argmax()].epoch)==cfg['selected_epoch']
            assert json.loads((dest/'refit/complete.json').read_text())['trained_epochs']==cfg['selected_epoch']
            scale=StandardScaler().fit(x.iloc[comp]);ct=torch.tensor(scale.transform(x),dtype=torch.float32)
            m=(ABMIL(in_dim=1280,dropout=.25) if kind=='pa' else DeepSurv(x.shape[1],.25)).cuda()
            m.load_state_dict(torch.load(dest/'refit/model.pth',map_location='cuda',weights_only=True))
            training=predict(m,kind,ct,data.path_features,comp)
            np.testing.assert_allclose(training.mean(),cfg['calibration_mean'],atol=1e-6,rtol=1e-6)
            np.testing.assert_allclose(training.std(),cfg['calibration_sd'],atol=1e-6,rtol=1e-6)
            replay=(predict(m,kind,ct,data.path_features,held)-cfg['calibration_mean'])/cfg['calibration_sd']
            np.testing.assert_allclose(replay,risks[held,column],atol=2e-5,rtol=2e-5)
            max_error=max(max_error,float(np.max(np.abs(replay-risks[held,column]))))
            del m;torch.cuda.empty_cache()
    assert sorted(seen)==pool.tolist()
    return risks,parts,max_error


def main():
    c,x,groups=inputs();rows=[];strata=[];coverage=[];arrays=[];baseline_audit=[];margin_coverage=[];max_error=0.;replayed=0
    for fold in range(5):
        assert (HERE/'completed'/f'fold_{fold}.json').exists()
        refs,parts,error=audit_references(fold,c,x);max_error=max(max_error,error)
        tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));fit=c.iloc[tr];val_risks=[]
        data=RadiomicsPaDataset(c,x,tr)
        t=fit.time.to_numpy();e=fit.event.to_numpy();i,j=comparable(t,e)
        same=parts[tr][i]==parts[tr][j];i,j=i[same],j[same]
        dp=refs[tr[i],0]-refs[tr[j],0];dc=refs[tr[i],1]-refs[tr[j],1]
        pc=dp>1e-8;cc=dc>1e-8
        targets={'B':np.ones(len(i)),'C':np.maximum(dp,0).clip(max=1),'D':np.maximum(np.maximum(dp,dc),0).clip(max=1)}
        keep={'B':np.ones(len(i),bool),'C':pc,'D':pc|cc}
        margin_coverage.append(dict(fold=fold,eligible_same_model_pairs=len(i),
            pa_correct_pairs=int(pc.sum()),ct_correct_pairs=int(cc.sum()),union_correct_pairs=int((pc|cc).sum()),
            ct_only_added_pairs=int((~pc&cc).sum()),both_correct_ct_raises_capped_margin=int((pc&cc&(targets['D']>targets['C'])).sum()),
            pa_margin_mean=float(targets['C'][pc].mean()),union_margin_mean=float(targets['D'][pc|cc].mean())))
        for label,mask in [('both_correct',pc&cc),('pa_only',pc&~cc),('ct_only',~pc&cc),('neither',~pc&~cc)]:
            coverage.append(dict(fold=fold,category=label,pairs=int(mask.sum()),fraction=float(mask.mean())))
        for arm in ['A','B','C','D']:
            root=HERE/'results'/arm/f'fold_{fold}';stored=json.loads((root/'metrics.json').read_text())
            history=pd.read_csv(root/'epochs.csv');assert int(history.iloc[history.val_cindex.argmax()].epoch)==stored['selected_epoch']
            teacher=build_teacher(x.shape[1],groups).cuda().eval().requires_grad_(False)
            teacher.load_state_dict(torch.load(HERE/'checkpoints'/arm/f'fold_{fold}/best_model.pth',map_location='cuda',weights_only=True))
            for split,ids in [('train',tr),('val',va)]:
                p=pd.read_csv(root/f'{split}_predictions.csv',dtype={'case_id':str});ref=c.iloc[ids]
                assert p.case_id.is_unique and set(p.case_id)==set(ref.case_id)
                p=p.set_index('case_id').loc[ref.case_id];r=p.risk_score.to_numpy()
                replay=[]
                with torch.no_grad():
                    for start in range(0,len(ids),32):
                        batch=ids[start:start+32]
                        replay.extend(teacher(data.features[batch].cuda(),torch.stack([data.path_features[k] for k in batch]).cuda())[0].cpu().numpy())
                np.testing.assert_allclose(r,replay,atol=2e-5,rtol=2e-5)
                np.testing.assert_allclose(p['dfs.month'],ref.time);assert np.array_equal(p['dfs.status'],ref.event)
                result=scores(r,ref,fit);assert abs(result['cindex']-stored[f'{split}_cindex'])<1e-7
                if split=='val':
                    for month in [36,60]:assert abs(result[f'auc_{month}m']-stored[f'auc_{month}m'])<1e-7
                    val_risks.append(r)
                    if arm=='A':
                        source=ROOT/'tests/58_teacher_information_path/results/B'/f'fold_{fold}/val_predictions.csv'
                        previous=pd.read_csv(source,dtype={'case_id':str}).set_index('case_id').loc[ref.case_id]
                        baseline_audit.append(dict(fold=fold,source='Test58-B',current_cindex=result['cindex'],
                            source_cindex=float(scores(previous.risk_score.to_numpy(),ref,fit)['cindex']),
                            max_risk_abs_difference=float(np.max(np.abs(r-previous.risk_score.to_numpy())))))
                rows.append(dict(arm=arm,fold=fold,split=split,selected_epoch=stored['selected_epoch'],risk_sd=float(r.std()),
                                 cox_loss=stored[f'{split}_loss'],**result));replayed+=1
                if split=='train':
                    predicted=r[i]-r[j]
                    for label,mask in [('both_correct',pc&cc),('pa_only',pc&~cc),('ct_only',~pc&cc),('neither',~pc&~cc)]:
                        strata.append(dict(arm=arm,fold=fold,category=label,pairs=int(mask.sum()),
                                           cindex=float(credit(r,i[mask],j[mask]).mean()) if mask.any() else None))
                    for target in ['B','C','D']:
                        mask=keep[target];v=targets[target][mask]-predicted[mask]
                        strata.append(dict(arm=arm,fold=fold,category=f'objective_{target}',pairs=int(mask.sum()),
                                           hinge=float(np.maximum(v,0).mean()) if len(v) else 0.,
                                           violation_fraction=float((v>0).mean()) if len(v) else 0.))
            del teacher;torch.cuda.empty_cache()
        arrays.append((np.stack(val_risks),c.iloc[va]))
    table=pd.DataFrame(rows);table.to_csv(HERE/'model_by_fold.csv',index=False)
    columns=['cindex','EE_cindex','EC_cindex','auc_36m','auc_60m','cox_loss','risk_sd','selected_epoch']
    means=table.groupby(['arm','split'])[columns].mean();means.to_csv(HERE/'summary.csv')
    pd.DataFrame(strata).to_csv(HERE/'train_reference_strata.csv',index=False)
    pd.DataFrame(coverage).to_csv(HERE/'reference_pair_coverage.csv',index=False)
    pd.DataFrame(margin_coverage).to_csv(HERE/'reference_margin_coverage.csv',index=False)
    pd.DataFrame(baseline_audit).to_csv(HERE/'baseline_reproduction.csv',index=False)
    refs=pd.concat([pd.read_csv(HERE/'reference_audits'/f'fold_{fold}.csv') for fold in range(5)])
    refs.to_csv(HERE/'reference_models_summary.csv',index=False)
    rng=np.random.default_rng(20261207);samples={};points={};pair_changes=[];bootstrap=1000
    comparisons=[('B-A',0,1),('C-A',0,2),('D-A',0,3),('C-B',1,2),('D-B',1,3),('D-C',2,3)]
    for fold,(r,ref) in enumerate(arrays):
        t=ref.time.to_numpy();e=ref.event.to_numpy();i,j=comparable(t,e);code=np.stack([credit(v,i,j) for v in r])
        counts=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=bootstrap)
        for label,mask in [('Overall',np.ones(len(i),bool)),('EE',e[j]>0),('EC',e[j]==0)]:
            weight=(counts[:,i[mask]]*counts[:,j[mask]]).astype(float);den=weight.sum(1);assert (den>0).all()
            for name,old,new in comparisons:
                key=(name,label);diff=code[new,mask]-code[old,mask]
                pair_changes.append(dict(fold=fold,contrast=name,stratum=label,pairs=int(mask.sum()),
                    corrected=int(((code[old,mask]==0)&(code[new,mask]==1)).sum()),
                    destroyed=int(((code[old,mask]==1)&(code[new,mask]==0)).sum()),net_credit=float(diff.sum()),
                    changed_pair_fraction=float((code[old,mask]!=code[new,mask]).mean())))
                points.setdefault(key,[]).append(float(diff.mean()));samples.setdefault(key,[]).append(weight@diff/den)
    paired=[]
    for (name,label),values in samples.items():
        d=np.stack(values).mean(0)
        paired.append(dict(contrast=name,stratum=label,delta_cindex=float(np.mean(points[(name,label)])),
                          ci95_lower=float(np.quantile(d,.025)),ci95_upper=float(np.quantile(d,.975)),bootstrap=bootstrap))
    paired=pd.DataFrame(paired);paired.to_csv(HERE/'paired_differences.csv',index=False)
    pd.DataFrame(pair_changes).to_csv(HERE/'pair_changes_by_fold.csv',index=False)
    text='# Test60：选择性预后关系监督\n\n全部80次训练在GPU：30次参考选轮、30次参考重训、20次联合教师训练。没有单模态权重初始化教师。\n\n'
    text+='## 四组结果\n\n'+means.to_markdown(floatfmt='.6f')
    text+='\n\n## 验证集配对差异\n\n'+paired.to_markdown(index=False,floatfmt='.6f')
    text+='\n\n## 训练参考关系覆盖（按fold内同一OOF模型比较）\n\n'+pd.DataFrame(coverage).groupby('category')[['pairs','fraction']].mean().to_markdown(floatfmt='.6f')
    text+='\n\nA=纯Cox；B=Cox+普通固定间隔hinge；C=Cox+病理正确关系hinge；D=Cox+病理/CT正确关系的最大截断间隔hinge。B/C/D均λ=1、间隔上限1，均仅比较同一OOF模型的留出患者。C/D除筛选关系外，也改变目标间隔，不能将C/D相对B的差异完全归因于筛选本身。\n'
    text+='\n参考风险在Outer Train内部三折交叉拟合，HELD同时排除在模型拟合、STOP选轮与尺度校准之外；CT尺度拟合和风险均值/SD均使用相应参考训练集。Outer Val参考风险始终为空，未用于关系构建。最终教师沿用Outer Val C-index选轮，非Nested；名义bootstrap条件于固定模型，不覆盖重训、选轮、多重比较与既往探索。\n'
    (HERE/'report.md').write_text(text)
    dump(HERE/'verification.json',dict(complete=True,device='cuda',reference_select_fits=30,reference_refit_fits=30,
        teacher_fits=20,teacher_prediction_sets_checked=replayed,teacher_checkpoints_replayed=20,reference_model_checkpoints_replayed=30,
        max_reference_replay_error=max_error,held_excluded_from_fit_stop_and_calibration=True,
        outer_val_reference_risks_all_nan=True,auxiliary_same_held_model_pairs_only=True,
        no_unimodal_weight_initialization=True,bootstrap=bootstrap,
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    print('PASS: 30 strict OOF model replays, 40 teacher prediction sets, AUC, selection and patient exclusion audits',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);main()
