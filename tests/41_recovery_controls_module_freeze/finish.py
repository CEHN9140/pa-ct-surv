"""Verify both completed studies before narrowly scoped publication."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
from controls import paired_interval
from module_freeze import MODULES,ARMS,COHORT,load_radiomics_cohort,cv_splits,metrics


def table(frame):return frame.to_markdown(index=False,floatfmt='.4f')


def main():
    results=HERE/'results';cohort=load_radiomics_cohort(COHORT);checked=0
    for study,filename,expected in [('controls','fold_metrics.csv',90),('freeze','trajectory.csv',160)]:
        assert json.loads((results/study/'completed.json').read_text())['folds']==5
        frame=pd.read_csv(results/study/filename);assert len(frame)==expected
        keys=['fold','model','split'] if study=='controls' else ['fold','arm','epoch','split']
        assert not frame.duplicated(keys).any()
        for fold,(train,val) in enumerate(cv_splits(cohort)):
            for row in frame[frame.fold.eq(fold)].itertuples():
                if study=='controls':risk=np.load(HERE/f'private/controls/fold_{fold}.npz')[row.model]
                else:risk=np.load(HERE/f'private/freeze/fold_{fold}/{row.arm}_risks.npz')[f'epoch{row.epoch}']
                assert risk.shape==(721,) and np.isfinite(risk).all()
                idx=train if row.split=='train' else val
                got=metrics(risk[idx],cohort.iloc[idx],cohort.iloc[train])
                for key,value in got.items():assert abs(value-getattr(row,key))<1e-8,(study,fold,key)
                checked+=1
    freeze_risks={arm:{} for arm in ARMS}
    for fold in range(5):
        folder=HERE/f'private/freeze/fold_{fold}';common=torch.load(folder/'epoch5.pth',map_location='cpu',weights_only=True)['model']
        old=np.load(ROOT/f'tests/40_transfer_alignment_stability/private/fold_{fold}/temporal.npz')
        for arm in ARMS:
            predictions=np.load(folder/f'{arm}_risks.npz');freeze_risks[arm][fold]=predictions['epoch30']
            np.testing.assert_allclose(predictions['epoch5'],old['e5_risk'],rtol=1e-4,atol=2e-5)
            if arm=='baseline':np.testing.assert_allclose(predictions['epoch30'],old['e30_risk'],rtol=1e-4,atol=2e-5)
            else:
                last=torch.load(folder/f'{arm}_epoch30.pth',map_location='cpu',weights_only=True)
                names=[k for k in common if k.startswith('mil.'+MODULES[arm]+'.')];assert names
                assert all(torch.equal(common[k],last[k]) for k in names)
    comparisons=pd.DataFrame([dict(arm=arm,reference='baseline',**paired_interval(cohort,freeze_risks[arm],freeze_risks['baseline'])) for arm in ARMS if arm!='baseline'])
    comparisons.to_csv(results/'freeze/paired_comparisons.csv',index=False)
    controls=pd.read_csv(results/'controls/summary.csv');freeze=pd.read_csv(results/'freeze/summary.csv')
    report='# Missing recovery controls and module-freezing interventions\n\n'
    report+='Both studies completed and independently re-evaluated. Five saved v8 folds, 721 patients / 251 events. Main-flow files and splits are unchanged.\n\n'
    report+='## CT recovery and ensemble controls\n\n'+table(controls)+'\n\n'
    report+='Matched paired validation comparisons (nominal conditional 95% intervals):\n\n'+table(pd.read_csv(results/'controls/paired_comparisons.csv'))+'\n\n'
    report+='Self-Ridge fits the CT baseline training risk; DFS Ridge-Cox fits observed time/event. Both use the test40 alpha grid and training-only inner selection. '
    report+='PA/fusion recoveries are unchanged test40 outputs. All averages standardize each risk using full outer-training predictions and use fixed weights0.5/0.5. '
    report+='An advantage over CT alone is insufficient to identify pathology knowledge transfer: compare specifically with self-Ridge+CT and Ridge-Cox+CT. '
    report+='Exceeding these controls would support a teacher-source contribution for these fitted readers, not prove its biological origin or a guaranteed dual-branch student benefit. '
    report+='A negative comparison would favor the simpler ensemble explanation and discourage immediate dual-branch expansion.\n\n'
    report+='## Epoch5 single-module freezes\n\n'+table(freeze)+'\n\n'+table(comparisons)+'\n\n'
    report+='All branches share their fold-specific epoch5 model, Adam moments and RNG states. No optimizer reset at the fork. '
    report+='Baseline epoch5/30 risks reproduce test40. Frozen parameter tensors were checked exactly against the shared checkpoint. '
    report+='Train/Val metrics use the same fixed checkpoint in eval mode. Patient-order hashes match across arms. '
    report+='Only the named parameter tensors are frozen: dropout stays active, and changing compression can change attention outputs even when attention parameters are frozen. '
    report+='Post means only512→256; risk head256→1 stays trainable. A benefit identifies an intervention effect on joint optimization, not the unique module causing overfitting.\n\n'
    report+='## Limits\n\n'
    report+='Outer-validation-selected existing teacher/CT risks and in-sample teacher targets are inherited. Three-fold probe CV does not retrain source models. '
    report+='Fixed epoch endpoints avoid selecting a freeze checkpoint using outer validation, but this same cohort has been explored repeatedly. '
    report+='One seed, multiple descriptive contrasts, no multiplicity adjustment. Bootstrap resamples patients within folds conditional on fixed models; it excludes training/selection uncertainty. '
    report+='These unimodal freezes and independent CT ensembles are diagnostic comparisons, not a replacement proposed teacher/student method. No teacher/student is initialized from trained unimodal baselines. '
    report+='No new dual-branch architecture is selected or trained in this experiment.\n'
    (results/'report.md').write_text(report)
    (results/'verification.json').write_text(json.dumps(dict(metric_rows_verified=checked,folds=5,patients=721,shared_epoch5_replay=True,baseline_epoch30_replay=True,frozen_tensor_equality=True),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged files; publication withheld')
    files=[p for p in HERE.glob('*') if p.suffix in {'.py','.md'}]
    files += [p for p in results.rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.md'}]
    assert all(p.stat().st_size<1024*1024 for p in files)
    subprocess.run(['git','add','-f','--',*[str(p.relative_to(ROOT)) for p in files]],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    assert set(staged)==set(str(p.relative_to(ROOT)) for p in files)
    subprocess.run(['git','commit','-m','Add matched risk-recovery controls and Epoch5 single-module freezing diagnostics'],cwd=ROOT,check=True)
    subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.postBuffer=1048576','-c','http.lowSpeedLimit=1','-c','http.lowSpeedTime=30','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2))
    print('Both studies verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
