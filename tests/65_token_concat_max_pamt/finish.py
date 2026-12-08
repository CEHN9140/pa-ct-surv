from protocol import *
import numpy as np,pandas as pd


def main():
    rows=[]
    for arm in ARMS:
        for fold in range(5):
            p=HERE/'results'/arm/f'fold_{fold}'
            done=json.loads((p/'completed.json').read_text())
            assert done['complete'] and done['device']=='cuda' and done['checkpoint_matches_selected_model']
            rows.append(json.loads((p/'metrics.json').read_text()))
    baseline=ROOT/'tests/64_cross_fusion_pooling/results/token_concat_max'
    for fold in range(5):
        ref=json.loads((baseline/f'fold_{fold}/metrics.json').read_text())
        rows.append(dict(ref,arm='no_pamt',topk=0,alignment_weight=0.))
    df=pd.DataFrame(rows);keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert len(df)==85 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby(['arm','topk','alignment_weight'])[keys].agg(['mean','std']).to_csv(HERE/'summary.csv')
    means=df.groupby('arm')[keys].mean().reindex(['no_pamt',*ARMS])
    base=means.loc['no_pamt','val_cindex']
    lines=['# Test65: Token Concat + Max Pool with PAMT','',
           '80 fresh GPU fits, 5 reused no-PAMT folds; same v8 folds, architecture and thesis optimizer.',
           'PAMT raw-dot topK sum before internal MHA projections; all 7 CT tokens remain in forward.',
           'TopK changes target mass and loss scale. Outer Val chooses first-best checkpoint; exploratory, not nested.','',
           '| Arm | Train C | Val C | AUC36 | AUC60 | Delta Val C vs no PAMT |',
           '|---|---:|---:|---:|---:|---:|']
    for arm,r in means.iterrows():
        lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.4f}' for k in keys)+f' | {r.val_cindex-base:+.4f} |')
    lines+=['','Selecting the best configuration from this repeatedly analyzed cohort does not establish superiority.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=80,reused_folds=5,device='cuda',
         selected_checkpoint_states_verified=True))


if __name__=='__main__':main()
