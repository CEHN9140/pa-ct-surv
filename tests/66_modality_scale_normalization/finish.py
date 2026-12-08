from protocol import *
import numpy as np,pandas as pd


def main():
    rows=[];scales=[];epochs=[];interventions=[]
    for arm in ARMS:
        for fold in range(5):
            p=HERE/'results'/arm/f'fold_{fold}';done=json.loads((p/'completed.json').read_text())
            assert done['complete'] and done['device']=='cuda' and done['checkpoint_matches_selected_model']
            row=json.loads((p/'metrics.json').read_text());rows.append(row)
            scales.append(pd.read_csv(p/'feature_scales.csv').assign(arm=arm,fold=fold))
            epochs.append(pd.read_csv(p/'epoch_feature_scales.csv').assign(arm=arm,fold=fold))
            it=pd.read_csv(p/'interventions.csv').assign(arm=arm,fold=fold);interventions.append(it)
            for key in ['train_cindex','val_cindex','auc_36m','auc_60m']:
                assert abs(it.loc[it['mask']=='full',key].iloc[0]-row[key])<1e-10
    df=pd.DataFrame(rows);keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert len(df)==20 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby('arm')[keys].agg(['mean','std']).to_csv(HERE/'summary.csv')
    sc=pd.concat(scales);ep=pd.concat(epochs);it=pd.concat(interventions)
    sc.to_csv(HERE/'feature_scales.csv',index=False);ep.to_csv(HERE/'epoch_feature_scales.csv',index=False)
    it.to_csv(HERE/'interventions.csv',index=False)
    sc.groupby(['arm','split']).mean(numeric_only=True).to_csv(HERE/'scale_summary.csv')
    it.groupby(['arm','mask']).mean(numeric_only=True).to_csv(HERE/'intervention_summary.csv')
    old=pd.read_csv(ROOT/'tests/64_cross_fusion_pooling/fold_metrics.csv')
    old=old[old.arm=='token_concat_max'].sort_values('fold');fresh=df[df.arm=='A'].sort_values('fold')
    for k in keys:np.testing.assert_allclose(old[k].to_numpy(),fresh[k].to_numpy(),atol=1e-10,rtol=0)
    refs=[]
    for name,folder in [('pathology','01_单模态病理'),('ct','02_单模态CT')]:
        r=pd.read_csv(ROOT/'毕业论文'/folder/'结果/metrics.csv')
        r=r[r.fold.astype(str).isin([str(i) for i in range(5)])].copy();assert len(r)==5
        refs.append(r[['fold',*keys]].assign(model=name))
    pd.concat(refs).to_csv(HERE/'independent_references.csv',index=False)
    means=df.groupby('arm')[keys].mean()
    lines=['# Test66: modality-scale normalization','',
           '20 fresh GPU fits; v8 five folds; Token Concat + Max Pool; Cox only. No affine normalization parameters.',
           'A:none; B:attention input LN only; C:concat LN only; D:both. Direct pathology concat uses raw Q until optional concat LN.',
           'Head 256->128->1. Same thesis optimizer, epoch/patience and Outer Val first-best selection; not nested.','',
           '| Arm | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|']
    for arm,r in means.iterrows():lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','A exactly reproduces Test64 no-PAMT metrics. Norm/response summaries are patient-mean token-L2 values, not causal importance.',
            'Response W_P Q and W_C H exclude shared bias and precede ReLU/Max; scale balance does not imply predictive balance.',
            'Input masks zero standardized CT or raw PA features; fusion-path masks zero direct PA or guided CT just before concat.',
            'CT masking retains learned biases; PA masking removes its direct and query roles. These frozen distribution-shift interventions do not prove clinical absence of information.',
            'Independent references reuse thesis PA/CT baselines with the same v8 split but different downstream architectures; not matched-capacity controls. No baseline weights initialize these teachers.',
            'All four arms and this cohort are exploratory; no automatic PAMT expansion.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,fits=20,device='cuda',baseline_reproduced=True,
         selected_checkpoint_states_verified=True,final_train_eval=True))


if __name__=='__main__':main()
