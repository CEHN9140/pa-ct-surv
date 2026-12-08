from protocol import *
import numpy as np,pandas as pd


def subgroup(path):
    f=pd.read_csv(path);t=f['dfs.month'].to_numpy(dtype=np.float32)
    e=f['dfs.status'].to_numpy().astype(bool);r=f.risk_score.to_numpy()
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(~e)[None,:]))
    i,j=np.where(mask);d=r[i]-r[j];s=np.where(d>1e-8,1.,np.where(d < -1e-8,0.,.5))
    return [dict(group=group,pairs=int(use.sum()),cindex=float(s[use].mean()))
            for group,use in [('overall',np.ones(len(i),dtype=bool)),('EE',e[j]),('EC',~e[j])]]


def main():
    rows=[];subs=[];refs=json.loads((HERE/'references.json').read_text())
    for arm in ('A','B','C','D'):
        base=HERE;source_arm=arm
        if arm in REFERENCES:
            folder,source_arm=REFERENCES[arm];base=ROOT/'tests'/folder
        for fold in range(5):
            p=base/'results'/source_arm/f'fold_{fold}'
            done=json.loads((p/'completed.json').read_text())
            assert done['complete'] and done['device']=='cuda' and done['checkpoint_matches_selected_model']
            if arm in refs:
                cp=base/'checkpoints'/source_arm/f'fold_{fold}'/'best_model.pth'
                assert hashlib.sha256(cp.read_bytes()).hexdigest()==refs[arm]['checkpoints'][str(fold)]
                assert hashlib.sha256((p/'metrics.json').read_bytes()).hexdigest()==refs[arm]['metrics'][str(fold)]
            row=json.loads((p/'metrics.json').read_text())
            rows.append(dict(row,arm=arm,reader='cross' if arm in REFERENCES else 'uniform',
                             alignment_weight=.1 if arm in ('B','D') else 0.,topk=4))
            for split in ('train','val'):
                subs.extend(dict(arm=arm,fold=fold,split=split,**s) for s in subgroup(p/f'{split}_predictions.csv'))
    df=pd.DataFrame(rows);keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert len(df)==20 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby('arm')[keys].agg(['mean','std']).to_csv(HERE/'summary.csv')
    sg=pd.DataFrame(subs);sg.to_csv(HERE/'subgroup_by_fold.csv',index=False)
    sg.groupby(['arm','split','group'])[['cindex','pairs']].mean().to_csv(HERE/'subgroup_summary.csv')
    means=df.groupby('arm')[keys].mean();contrasts=[]
    for fold in range(5):
        f=df[df.fold==fold].set_index('arm')
        for name,plus,minus in [('PAMT_cross','B','A'),('PAMT_uniform','D','C'),
                                ('Uniform_without_PAMT','C','A'),('Uniform_with_PAMT','D','B')]:
            contrasts.append(dict(fold=fold,comparison=name,**{k:float(f.loc[plus,k]-f.loc[minus,k]) for k in keys}))
        contrasts.append(dict(fold=fold,comparison='PAMT_by_reader_interaction',
            **{k:float((f.loc['D',k]-f.loc['C',k])-(f.loc['B',k]-f.loc['A',k])) for k in keys}))
    pd.DataFrame(contrasts).to_csv(HERE/'factorial_contrasts.csv',index=False)
    lines=['# Test68: learned vs uniform CT reader x PAMT','',
        'A/B reuse 10 audited model-folds; C/D are 10 fresh GPU fits. No downstream unimodal initialization.',
        'A:cross/no PAMT; B:cross/Top4 lambda0.1; C:uniform/no PAMT; D:uniform/Top4 lambda0.1.',
        'Uniform weights start at epoch1; preserve V/output projections and original per-query attention-weight dropout.',
        'Uniform H is identical across queries in eval, but not necessarily in training because of attention dropout.',
        'Token Concat+Max Pool, head256->128->1, same thesis optimizer and v8 folds. Outer Val first-best selection, not nested.','',
        '| Arm | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|']
    for arm,r in means.iterrows():lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','PAMT still uses pre-MHA Q/CT embeddings; internal MHA Q/K projections have no predictive role in uniform arms.',
        'Archived B was selected in a 16-configuration search; this comparison is exploratory and does not account for that selection.',
        'Similar final performance is not an equivalence proof. A positive D-C supports PAMT usefulness without learned reader weights, not a unique upstream causal mechanism.',
        'No low-rank local interaction has been added in this factorial experiment.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=10,reused_folds=10,device='cuda',
         selected_checkpoint_states_verified=True,reference_hashes_verified=True))


if __name__=='__main__':main()
