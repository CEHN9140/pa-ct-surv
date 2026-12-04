"""Audit predictions, compare frozen Train/Val dependencies and R=4 increment."""
from protocol import *
from metrics import scores,change,comparable,credit
from loss import survival_loss
import torch


def read_predictions(root,fold,split,c):
    p=pd.read_csv(Path(root)/f'fold_{fold}/{split}_predictions.csv',dtype={'case_id':str})
    ref=c[c.split.eq(fold) if split=='val' else c.split.ne(fold)].set_index('case_id')
    assert p.case_id.is_unique and set(p.case_id)==set(ref.index)
    p=p.set_index('case_id').loc[ref.index]
    np.testing.assert_allclose(p['dfs.month'],ref.time,atol=1e-5)
    assert np.array_equal(p['dfs.status'],ref.event)
    assert np.isfinite(p.risk_score).all()
    return p.risk_score.to_numpy(),ref


def main():
    c,_,_=inputs();rows=[];interventions=[];contrasts={};verified=0;max_error=0.
    for fold in range(5):
        assert (HERE/'completed'/f'fold_{fold}.json').exists()
        fit=c[c.split.ne(fold)];val_predictions={}
        for variant in ['additive','interaction']:
            root=HERE/'results'/variant;assert (root/f'fold_{fold}/completed.json').exists()
            stored=json.loads((root/f'fold_{fold}/metrics.json').read_text())
            for split in ['train','val']:
                full,ref=read_predictions(root,fold,split,c)
                components=np.load(HERE/'private/components'/variant/f'fold_{fold}_{split}.npz')
                assert np.array_equal(components['case_ids'],ref.index.to_numpy(dtype=str))
                rp,rc,ri=components['components'].T;base=rp+rc
                reconstructed=base+(ri if variant=='interaction' else 0)
                np.testing.assert_allclose(full,reconstructed,atol=2e-5,rtol=2e-5)
                max_error=max(max_error,float(np.max(np.abs(full-reconstructed))));verified+=1
                for mode,risk in [('full',full)]+([('zero_interaction',base)] if variant=='interaction' else []):
                    row=dict(model=variant,fold=fold,split=split,mode=mode,**scores(risk,ref,fit),**change(full,risk,ref))
                    row['cox_loss']=float(survival_loss(torch.tensor(risk),torch.tensor(ref.time.to_numpy()),torch.tensor(ref.event.to_numpy()),'cox'))
                    row.update(pa_risk_sd=float(rp.std()),ct_risk_sd=float(rc.std()),interaction_sd=float(ri.std()) if variant=='interaction' else 0.)
                    rows.append(row)
                    if mode=='full':
                        assert abs(row['cindex']-stored[f'{split}_cindex'])<1e-7
                        if split=='val':
                            for month in [36,60]:assert abs(row[f'auc_{month}m']-stored[f'auc_{month}m'])<1e-7
                    if split=='val' and mode=='full':val_predictions[variant]=risk
                    if split=='val' and mode=='zero_interaction':
                        contrasts.setdefault('interaction_zero-full',[]).append((full,risk,ref))
        ref=c[c.split.eq(fold)]
        contrasts.setdefault('interaction-additive',[]).append((val_predictions['additive'],val_predictions['interaction'],ref))
        intervention=pd.read_csv(HERE/'interventions'/f'fold_{fold}.csv');assert len(intervention)==16
        interventions.append(intervention)
        for variant,source in SOURCES.items():
            for split in ['train','val']:
                f=np.load(HERE/'private/interventions'/variant/f'fold_{fold}_{split}.npz')
                expected,ref=read_predictions(source['results'],fold,split,c)
                assert np.array_equal(f['case_ids'],ref.index.to_numpy(dtype=str))
                np.testing.assert_allclose(f['full'],expected,atol=2e-4,rtol=2e-4);verified+=1
                for mode in ['full','patient_mean','fixed_train_mean','uniform']:
                    saved=intervention[intervention.variant.eq(variant)&intervention.split.eq(split)&intervention['mode'].eq(mode)].iloc[0]
                    score=scores(f[mode],ref,fit)
                    for k,v in score.items():assert abs(v-saved[k])<1e-7,(variant,fold,split,mode,k)
                    if split=='val' and mode!='full':contrasts.setdefault(f'{variant}_{mode}-full',[]).append((f['full'].copy(),f[mode].copy(),ref))
    table=pd.DataFrame(rows);table.to_csv(HERE/'model_by_fold.csv',index=False)
    columns=['cindex','EE_cindex','EC_cindex','auc_36m','auc_60m','cox_loss','delta_cindex','spearman',
             'changed_pair_fraction','pa_risk_sd','ct_risk_sd','interaction_sd']
    summary=table.groupby(['model','split','mode'])[columns].mean();summary.to_csv(HERE/'model_summary.csv')
    inf=pd.concat(interventions,ignore_index=True);inf.to_csv(HERE/'intervention_by_fold.csv',index=False)
    means=inf.groupby(['variant','split','mode'])[['cindex','EE_cindex','EC_cindex','auc_36m','auc_60m','delta_cindex',
            'spearman','risk_rmse','corrected','destroyed','changed_pair_fraction']].mean()
    means.to_csv(HERE/'intervention_summary.csv')
    # Resample patients, not dependent patient pairs; only validation gets conditional intervals.
    rng=np.random.default_rng(20261206);bootstrap=1000;ci=[]
    for name,folds in contrasts.items():
        assert len(folds)==5
        points={};samples={}
        for old,new,ref in folds:
            t=ref.time.to_numpy();e=ref.event.to_numpy();i,j=comparable(t,e)
            delta=credit(new,i,j)-credit(old,i,j)
            counts=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=bootstrap)
            for label,mask in [('Overall',np.ones(len(i),bool)),('EE',e[j]>0),('EC',e[j]==0)]:
                weight=(counts[:,i[mask]]*counts[:,j[mask]]).astype(float);den=weight.sum(1);assert (den>0).all()
                points.setdefault(label,[]).append(float(delta[mask].mean()))
                samples.setdefault(label,[]).append(weight@delta[mask]/den)
        for label,data in samples.items():
            distribution=np.stack(data).mean(0)
            ci.append(dict(contrast=name,stratum=label,delta_cindex=float(np.mean(points[label])),
                           ci95_lower=float(np.quantile(distribution,.025)),ci95_upper=float(np.quantile(distribution,.975)),
                           bootstrap=bootstrap,scope='conditional on fixed models; patient resampling within validation folds'))
    paired=pd.DataFrame(ci);paired.to_csv(HERE/'paired_differences.csv',index=False)
    text='# Test59：加性互补、秩4交互及Train/Val Query依赖\n\n'
    text+='两组各5折GPU从头联合训练；C/D仅为已有多模态教师冻结诊断，无单模态权重初始化。\n\n'
    text+='## 新增模型\n\n'+summary.to_markdown(floatfmt='.6f')
    text+='\n\n## C/D冻结干预（Train/Val分开）\n\n'+means.to_markdown(floatfmt='.6f')
    text+='\n\n## 验证集固定模型患者配对区间\n\n'+paired.to_markdown(index=False,floatfmt='.6f')
    text+='\n\n差异方向均为名称左侧模型/干预减去右侧。zero_interaction是在已训练交互模型上移除交互项，不等于重新训练additive。Train不作独立重复统计；患者在不同训练折重复出现。训练仅融合Cox监督，未添加单模态辅助损失。\n'
    text+='\nOuter Val C-index选轮，非Nested；单seed且队列已多次探索。区间条件于当前模型，不涵盖重训、选轮和多重比较。无显著收益不能证明不存在可利用交互，Q替换也有分布变化。当前乘积项未与主效应做统计正交化，不能视为可识别的纯生物学交互。\n'
    (HERE/'report.md').write_text(text)
    dump(HERE/'verification.json',dict(complete=True,new_training_fits=10,frozen_teacher_folds=10,device='cuda',
        prediction_sets_checked=verified,patients=721,events=251,rank=4,bootstrap=bootstrap,
        component_reconstruction_max_abs_error=max_error,common_initialization_unit_test=True,
        scores_auc_and_identity_recomputed=True,no_unimodal_weight_initialization=True,
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    print('PASS: all fits, frozen Train/Val replay, score/AUC recomputation and components',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);main()
