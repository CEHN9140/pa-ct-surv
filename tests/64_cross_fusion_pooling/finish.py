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
    df=pd.DataFrame(rows);keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert len(df)==45 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    summary=df.groupby(['arm','fusion','pool'])[keys].agg(['mean','std'])
    summary.to_csv(HERE/'summary.csv')
    means=df.groupby('arm')[keys].mean().reindex(ARMS)
    lines=['# Test64: three fusion designs x three token pooling methods','',
           '45 fresh GPU fits. Same v8 five folds and thesis optimizer settings. Fused Cox only.',
           'Pooling is across 25 tokens, retaining 256 channels. ABMIL denotes plain attention pooling, not gated attention.',
           'MLP risk heads: 512->256->128->1 for separate pooling, 256->128->1 otherwise; hidden LayerNorm/ReLU/Dropout0.25.',
           'Outer Val selects first-best epoch; not nested. Existing global X-only Radiomics filtering retained.','',
           '| Arm | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|']
    for arm,row in means.iterrows():lines.append('| '+arm+' | '+' | '.join(f'{row[k]:.4f}' for k in keys)+' |')
    lines+=['','Within each fusion design pooling is the main change; across fusion designs parameter counts differ.',
            'Selecting the largest mean from nine exploratory arms is not independent validation of superiority.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,fits=45,device='cuda',selected_checkpoint_states_verified=True))


if __name__=='__main__':main()
