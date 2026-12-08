from protocol import *
import numpy as np,pandas as pd


def subgroup(path):
    f=pd.read_csv(path);t=f['dfs.month'].to_numpy(dtype=np.float32)
    e=f['dfs.status'].to_numpy().astype(bool);r=f.risk_score.to_numpy()
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(~e)[None,:]))
    i,j=np.where(mask);d=r[i]-r[j];s=np.where(d>1e-8,1.,np.where(d < -1e-8,0.,.5))
    return [dict(group=g,pairs=int(use.sum()),cindex=float(s[use].mean()))
            for g,use in [('overall',np.ones(len(i),dtype=bool)),('EE',e[j]),('EC',~e[j])]]


def main():
    rows=[];subs=[];refs=json.loads((HERE/'references.json').read_text())
    assert json.loads((HERE/'gpu_preflight.json').read_text())['passed']
    for arm in ('A','B','C'):
        base=HERE;source_arm=arm
        if arm in REFERENCES:
            folder,source_arm=REFERENCES[arm];base=ROOT/'tests'/folder
        for fold in range(5):
            p=base/'results'/source_arm/f'fold_{fold}';done=json.loads((p/'completed.json').read_text())
            assert done['complete'] and done['device']=='cuda' and done['checkpoint_matches_selected_model']
            if arm in refs:
                cp=base/'checkpoints'/source_arm/f'fold_{fold}'/'best_model.pth'
                assert hashlib.sha256(cp.read_bytes()).hexdigest()==refs[arm]['checkpoints'][str(fold)]
                assert hashlib.sha256((p/'metrics.json').read_bytes()).hexdigest()==refs[arm]['metrics'][str(fold)]
            rows.append(dict(json.loads((p/'metrics.json').read_text()),arm=arm))
            for split in ('train','val'):
                subs.extend(dict(arm=arm,fold=fold,split=split,**s) for s in subgroup(p/f'{split}_predictions.csv'))
    df=pd.DataFrame(rows);keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert len(df)==15 and np.isfinite(df[keys].to_numpy()).all()
    df.to_csv(HERE/'fold_metrics.csv',index=False)
    df.groupby('arm')[keys].agg(['mean','std']).to_csv(HERE/'summary.csv')
    sg=pd.DataFrame(subs);sg.to_csv(HERE/'subgroup_by_fold.csv',index=False)
    sg.groupby(['arm','split','group'])[['cindex','pairs']].mean().to_csv(HERE/'subgroup_summary.csv')
    dif=[]
    for fold in range(5):
        f=df[df.fold==fold].set_index('arm')
        for plus,minus in [('B','A'),('C','A')]:
            dif.append(dict(fold=fold,comparison=f'{plus}-{minus}',**{k:float(f.loc[plus,k]-f.loc[minus,k]) for k in keys}))
    pd.DataFrame(dif).to_csv(HERE/'paired_differences.csv',index=False)
    import subprocess
    subprocess.run([sys.executable,str(HERE/'diagnostics.py')],cwd=ROOT,check=True)
    means=df.groupby('arm')[keys].mean()
    lines=['# Test71: Cross-Attention temperature training comparison','',
        'A: tau=1 (reused Test65 best PAMT); B: tau=1/16; C: tau=1/64.',
        'PAMT Top4 lambda0.1 and its external dot-product temperature remain unchanged.',
        'Same v8 five folds, Token Concat+Max Pool, head256->128->1, seed123. Ten fresh GPU fits; five baseline model-folds reused.',
        'All new models jointly initialized from scratch; no project-trained unimodal checkpoints.',
        'The only changed forward operation is SDPA scale=1/(sqrt(256)*tau). Attention dropout and Q/K/V gradients are preserved.','',
        '| Arm | Train C | Val C | AUC36 | AUC60 |','|---|---:|---:|---:|---:|']
    for arm,r in means.iterrows():lines.append('| '+arm+' | '+' | '.join(f'{r[k]:.4f}' for k in keys)+' |')
    lines+=['','## Validation pair subgroups','', '| Arm | EE C | EC C |','|---|---:|---:|']
    for arm in ('A','B','C'):
        v=sg[(sg.arm==arm)&(sg.split=='val')].groupby('group').cindex.mean()
        lines.append(f'| {arm} | {v["EE"]:.4f} | {v["EC"]:.4f} |')
    att=pd.read_csv(HERE/'attention_summary.csv');lines+=['','## Selected-checkpoint validation attention','',
        '| Arm | Logit row std | Normalized entropy | Query attention cosine | H cosine | H centered energy |',
        '|---|---:|---:|---:|---:|---:|']
    for _,r in att[att.split=='val'].iterrows():
        fields=['logits_row_std_mean','attention_normalized_entropy_mean','attention_cosine_mean','H_cosine_mean','H_centered_energy_ratio']
        lines.append('| '+r['arm']+' | '+' | '.join(f'{r[k]:.6f}' for k in fields)+' |')
    lines+=['','All means average five fold-level values; EE/EC are descriptive comparable-pair metrics within folds.',
        'Outer Val first-best epoch selection, not nested CV. Baseline PAMT configuration previously selected from16 arms; single seed and reused cohort; exploratory.',
        'Increasing attention diversity is not itself evidence of prognostic gain. New training may compensate for temperature via changing Q/K norms.',
        'Full training files, checkpoints and individual predictions remain local. No multiplicative interaction, extra normalization or student training.']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'verification.json',dict(complete=True,new_fits=10,reused_folds=5,device='cuda',
         gpu_preflight=True,selected_checkpoint_states_verified=True,reference_hashes_verified=True,attention_diagnostics_completed=True))



if __name__=='__main__':main()
