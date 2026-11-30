"""Replay endpoints and metrics, then publish only small experiment artifacts."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tests/41_recovery_controls_module_freeze'))
from controls import paired_interval
from run import RATES,COHORT,load_radiomics_cohort,cv_splits,metrics


def main():
    cohort=load_radiomics_cohort(COHORT);root=HERE/'results';checked=0;tables=[];contrasts=[]
    for study in ['pathology','teacher']:
        folder=root/study;assert json.loads((folder/'completed.json').read_text())['folds']==5
        frame=pd.read_csv(folder/'trajectory.csv');assert len(frame)==200
        assert not frame.duplicated(['fold','arm','epoch','split']).any()
        risks={arm:{} for arm in RATES}
        for fold,(train,val) in enumerate(cv_splits(cohort)):
            for arm in RATES:
                values=np.load(HERE/f'private/{study}/fold_{fold}/{arm}_risks.npz')
                risks[arm][fold]=values['epoch30']
                for epoch in [5,10,20,30]:
                    r=values[f'epoch{epoch}'];assert r.shape==(721,) and np.isfinite(r).all()
                    for split,idx in [('train',train),('val',val)]:
                        saved=frame[(frame.fold==fold)&(frame.arm==arm)&(frame.epoch==epoch)&(frame.split==split)].iloc[0]
                        got=metrics(r[idx],cohort.iloc[idx],cohort.iloc[train])
                        for key,value in got.items():assert abs(value-saved[key])<1e-8,(study,fold,arm,key)
                        checked+=1
                if arm=='baseline':reference=values['epoch5']
                else:np.testing.assert_array_equal(values['epoch5'],reference)
            if study=='pathology':
                old=ROOT/f'tests/41_recovery_controls_module_freeze/private/freeze/fold_{fold}'
                for arm,oldname in [('baseline','baseline'),('freeze','freeze_patch')]:
                    previous=np.load(old/f'{oldname}_risks.npz')
                    for epoch in [5,10,20,30]:np.testing.assert_array_equal(previous[f'epoch{epoch}'],np.load(HERE/f'private/pathology/fold_{fold}/{arm}_risks.npz')[f'epoch{epoch}'])
            else:
                dest=HERE/f'private/teacher/fold_{fold}'
                common=torch.load(dest/'epoch5.pth',map_location='cpu',weights_only=True)['model']
                last=torch.load(dest/'freeze_epoch30.pth',map_location='cpu',weights_only=True)
                names=[k for k in common if k.startswith('pa_branch.compression.')];assert names
                assert all(torch.equal(common[k],last[k]) for k in names)
        for arm in RATES:
            if arm!='baseline':contrasts.append(dict(study=study,arm=arm,reference='baseline',**paired_interval(cohort,risks[arm],risks['baseline'])))
            if arm not in ['baseline','freeze']:contrasts.append(dict(study=study,arm=arm,reference='freeze',**paired_interval(cohort,risks[arm],risks['freeze'])))
        summary=pd.read_csv(folder/'summary.csv');tables.append((study,summary))
    comparisons=pd.DataFrame(contrasts);comparisons.to_csv(root/'paired_comparisons.csv',index=False)
    text='# Projection learning-rate intervention after epoch5\n\n'
    text+='All studies completed on the same v8 five folds, seed123. Fixed epoch30 primary endpoint; no validation-selected learning rate or checkpoint. '
    text+='Pathology adds15 continuations; its baseline and freeze controls are unchanged test41 predictions. Teacher has25 continuations after five newly initialized joint warmups.\n\n'
    for study,summary in tables:
        text+='## '+study+'\n\n'+summary[summary.epoch.isin([5,30])].to_markdown(index=False,floatfmt='.4f')+'\n\n'
    text+='## Conditional paired endpoint comparisons\n\n'+comparisons.to_markdown(index=False,floatfmt='.4f')+'\n\n'
    text+='The named rate applies only to the first1280→512 projection after epoch5. Other parameters keep1e-4, Adam moments are retained, coupled WD5e-4 and dropout.25 stay fixed. '
    text+='Teacher uses Cox+10PAMT Top2 throughout; its CT branch, pathology branch, Q projection and fusion train jointly from the teacher’s own new initialization. '
    text+='Rate0 freezes only the compression parameters; training-mode dropout stays active. Unchanged weights do not imply unchanged downstream attention outputs.\n\n'
    text+='## How to assess the result\n\n'
    text+='Improving epoch30 over a deteriorated baseline shows reduced late degradation; it does not establish improvement over early stopping or over the original best teacher. '
    text+='Compare each method with both its epoch5 performance and freeze control, including EE/EC, AUC and fold consistency. '
    text+='Projection drift describes parameter displacement, not biological feature preservation. Any pathology effect need not transfer to a jointly trained teacher. '
    text+='No new learning rate is selected or copied into the main method by this diagnostic.\n\n'
    text+='## Limits\n\n'
    text+='Single seed, extensively reused cohort, multiple uncorrected comparisons. Bootstrap resamples patients within each fold conditional on fixed models and excludes training/selection uncertainty. '
    text+='These interventions change joint optimization and cannot assign a unique causal contribution to projection parameter count. '
    text+='Pathology diagnostic checkpoint reuse does not initialize any proposed teacher/student. No teacher/student loads trained unimodal weights.\n'
    (root/'report.md').write_text(text)
    (root/'verification.json').write_text(json.dumps(dict(metric_rows_verified=checked,patients=721,folds=5,pathology_controls_unchanged=True,teacher_frozen_projection_tensor_equality=True,source_or_initialized_teacher='new jointly trained modules only'),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged files; publication withheld')
    files=[p for p in HERE.glob('*') if p.suffix in {'.py','.md'}]
    files += [p for p in root.rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.md'}]
    assert all(p.stat().st_size<1024*1024 for p in files)
    subprocess.run(['git','add','-f','--',*[str(p.relative_to(ROOT)) for p in files]],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines();assert set(staged)==set(str(p.relative_to(ROOT)) for p in files)
    subprocess.run(['git','commit','-m','Add projection learning-rate interventions in pathology and joint PAMT teacher'],cwd=ROOT,check=True)
    subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.postBuffer=1048576','-c','http.lowSpeedLimit=1','-c','http.lowSpeedTime=30','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2))
    print('Both studies verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
