"""Verify fixed-endpoint diagnostics before scoped publication."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
from experiment import FREEZES,RANK,source,COHORT,load_radiomics_cohort,cv_splits,metrics
sys.path.insert(0,str(ROOT/'tests/41_recovery_controls_module_freeze'))
from controls import paired_interval


def main():
    root=HERE/'results';cohort=load_radiomics_cohort(COHORT);checked=0;comparisons=[];tables=[]
    for study in ['pathology','teacher']:
        folder=root/study;assert json.loads((folder/'completed.json').read_text())['folds']==5
        frame=pd.read_csv(folder/'trajectory.csv');arms=['baseline','freeze_patch']+(['lowrank16'] if study=='pathology' else list(FREEZES))
        assert len(frame)==len(arms)*5*4*2 and not frame.duplicated(['fold','arm','epoch','split']).any()
        risks={a:{} for a in arms}
        for fold,(train,val) in enumerate(cv_splits(cohort)):
            original=source(study,fold);common=torch.load(original/'epoch5.pth',map_location='cpu',weights_only=True)['model']
            dest=HERE/f'private/{study}/fold_{fold}'
            for arm in arms:
                values=np.load(dest/f'{arm}_risks.npz');risks[arm][fold]=values['epoch30']
                for epoch in [5,10,20,30]:
                    r=values[f'epoch{epoch}'];assert r.shape==(721,) and np.isfinite(r).all()
                    for split,idx in [('train',train),('val',val)]:
                        row=frame[(frame.fold==fold)&(frame.arm==arm)&(frame.epoch==epoch)&(frame.split==split)].iloc[0]
                        for key,value in metrics(r[idx],cohort.iloc[idx],cohort.iloc[train]).items():assert abs(value-row[key])<1e-8,(study,fold,arm,key)
                        checked+=1
                if arm=='baseline':reference=values['epoch5']
                else:np.testing.assert_array_equal(values['epoch5'],reference)
                if arm in ['baseline','freeze_patch']:
                    oldname='freeze' if study=='teacher' and arm=='freeze_patch' else arm
                    old=np.load(original/f'{oldname}_risks.npz')
                    for epoch in [5,10,20,30]:np.testing.assert_array_equal(values[f'epoch{epoch}'],old[f'epoch{epoch}'])
                else:
                    last=torch.load(dest/f'{arm}_epoch30.pth',map_location='cpu',weights_only=True)
                    names=['mil.compression.0.weight','mil.compression.0.bias'] if study=='pathology' else [k for k in common if any(k.startswith(n+'.') for n in FREEZES[arm])]
                    assert names and all(torch.equal(last[k],common[k]) for k in names)
                    if study=='pathology':
                        assert last['mil.compression.0.A'].shape==(RANK,1280) and last['mil.compression.0.B'].shape==(512,RANK)
        for arm in arms[2:]:
            for reference in ['baseline','freeze_patch']:comparisons.append(dict(study=study,arm=arm,reference=reference,**paired_interval(cohort,risks[arm],risks[reference])))
        tables.append((study,pd.read_csv(folder/'summary.csv')))
    contrasts=pd.DataFrame(comparisons);contrasts.to_csv(root/'paired_comparisons.csv',index=False)
    text='# Low-rank projection and joint-teacher module interventions\n\n'
    text+='Both prespecified studies completed. Same v8 five folds, 721 patients / 251 events. Fixed epoch30 endpoint and seed123; no validation rank/module/checkpoint selection. '
    text+='Five new pathology continuations and25 teacher continuations, with unchanged historical baseline/projection-freeze controls.\n\n'
    for study,frame in tables:text+='## '+study+'\n\n'+frame[frame.epoch.isin([5,30])].to_markdown(index=False,floatfmt='.4f')+'\n\n'
    text+='## Paired fixed-endpoint differences\n\n'+contrasts.to_markdown(index=False,floatfmt='.4f')+'\n\n'
    text+='## Controlled implementation\n\n'
    text+='Low-rank W0 and b0 equal the common epoch5 projection and remain exactly fixed. Rank16 A/B have28672 trainable weights, scale1, A Kaiming-uniform and B zero initially. '
    text+='The initial prediction function was checked against the common checkpoint. Unaffected Adam moments are retained; A/B start with fresh moments. '
    text+='Thus rank restriction changes parameterization, optimizer geometry and regularization as well as parameter count. It is not a pure count intervention.\n\n'
    text+='Teacher freezes target CT group encoders, external Query mapping, internal Cross-Attention parameters, fusion head, or both first PA/CT input mappings. '
    text+='The joint epoch5 teacher is reused from test42 and originally started from new downstream weights. No trained unimodal weights initialize this teacher. '
    text+='Cox+10PAMT Top2, lr1e-4, coupled WD5e-4, dropout.25, merged-tail Cox32 remain unchanged. '
    text+='Frozen parameters remain exactly equal, dropout stays active and gradients flow through frozen layers. Changing upstream inputs can change a frozen module’s outputs. '
    text+='All branches match their saved common patient-order hashes and initial risk predictions.\n\n'
    text+='## Interpretation\n\n'
    text+='Compare each intervention with both the overtrained baseline and its epoch5 result, including EE/EC and36/60m AUC. '
    text+='Recovering late performance does not show superiority to early stopping or a new best teacher. '
    text+='A freeze effect identifies a restriction on joint optimization, not a unique biological or module-level root cause. '
    text+='Low rank need not preserve all useful pretrained information. No configuration is copied into the main method automatically.\n\n'
    text+='Single seed, repeated cohort exploration, multiple nominal contrasts without multiplicity correction. '
    text+='Patient bootstrap is conditional on fixed fitted models and omits training/selection uncertainty. '
    text+='Pathology checkpoint continuation is a unimodal diagnostic only, not the proposed teacher/student initialization.\n'
    (root/'report.md').write_text(text)
    (root/'verification.json').write_text(json.dumps(dict(metric_rows_verified=checked,folds=5,patients=721,unchanged_controls=True,rank=RANK,frozen_tensor_equality=True,no_unimodal_teacher_initialization=True),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged changes; publication withheld')
    files=[p for p in HERE.glob('*') if p.suffix in {'.py','.md'}]
    files += [p for p in root.rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.md'}]
    assert all(p.stat().st_size<1024*1024 for p in files)
    subprocess.run(['git','add','-f','--',*[str(p.relative_to(ROOT)) for p in files]],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines();assert set(staged)==set(str(p.relative_to(ROOT)) for p in files)
    subprocess.run(['git','commit','-m','Add low-rank pathology projection and matched teacher module-freezing diagnostics'],cwd=ROOT,check=True)
    subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.postBuffer=1048576','-c','http.lowSpeedLimit=1','-c','http.lowSpeedTime=30','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2))
    print('Both studies verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
