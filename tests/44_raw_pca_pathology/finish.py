"""Checkpoint inference replay, metrics and scoped numerical-only publication."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
from experiment import EPOCHS,COHORT,build_model,baseline_risks,load_radiomics_cohort,load_path_feature,cv_splits,predict,metrics
sys.path.insert(0,str(ROOT/'tests/41_recovery_controls_module_freeze'))
from controls import paired_interval


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for checkpoint replay')
    torch.set_num_threads(1);device=torch.device('cuda:0');root=HERE/'results';cohort=load_radiomics_cohort(COHORT)
    bags=[load_path_feature(p,1280) for p in cohort.pa_path]
    class Data(Dataset):
        def __len__(self):return len(cohort)
        def __getitem__(self,i):
            p=cohort.iloc[i];return bags[i],torch.tensor(p.event,dtype=torch.float32),torch.tensor(p.time,dtype=torch.float32),p.pa_id
    data=Data();all_rows=[];checked=0;risks={a:{} for a in ['learned_projection','raw_direct','fixed_pca']}
    for arm in ['raw_direct','fixed_pca']:
        folder=root/arm;assert json.loads((folder/'completed.json').read_text())['folds']==5
        frame=pd.read_csv(folder/'trajectory.csv');assert len(frame)==5*len(EPOCHS)*2 and not frame.duplicated(['arm','fold','epoch','split']).any()
        audits=json.loads((folder/'audit.json').read_text())
        for fold,(train,val) in enumerate(cv_splits(cohort)):
            private=HERE/f'private/{arm}/fold_{fold}';values=np.load(private/'risks.npz');risks[arm][fold]=values['epoch30']
            for epoch in EPOCHS:
                r=values[f'epoch{epoch}'];assert r.shape==(721,) and np.isfinite(r).all()
                for split,idx in [('train',train),('val',val)]:
                    saved=frame[(frame.fold==fold)&(frame.epoch==epoch)&(frame.split==split)].iloc[0]
                    for key,value in metrics(r[idx],cohort.iloc[idx],cohort.iloc[train]).items():assert abs(value-saved[key])<1e-8,(arm,fold,epoch,key)
                    checked+=1
            pca=None
            if arm=='fixed_pca':
                cached=np.load(private/'pca.npz');pca=SimpleNamespace(components_=cached['components'],mean_=cached['mean'])
                audit=next(row for row in audits if row['fold']==fold)
                assert audit['pca_fit_patient_hash']==hashlib.sha256('\n'.join(cohort.iloc[train].pa_id).encode()).hexdigest()
                assert audit['pca_fit_patch_count']==len(train)*25 and audit['pca_validation_overlap']==0
            model=build_model(arm,pca).to(device);model.load_state_dict(torch.load(private/'epoch30.pth',map_location=device,weights_only=True))
            np.testing.assert_allclose(predict(model,data,'pathology',device),values['epoch30'],rtol=1e-4,atol=2e-5)
            if pca is not None:
                np.testing.assert_array_equal(model.mil.compression[0].weight.detach().cpu().numpy(),pca.components_)
        all_rows.extend(frame.to_dict('records'))
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        for epoch in EPOCHS:
            r=baseline_risks(cohort,fold,epoch)
            if epoch==30:risks['learned_projection'][fold]=r
            for split,idx in [('train',train),('val',val)]:all_rows.append(dict(arm='learned_projection',fold=fold,epoch=epoch,split=split,**metrics(r[idx],cohort.iloc[idx],cohort.iloc[train])))
    frame=pd.DataFrame(all_rows);frame.to_csv(root/'all_trajectory.csv',index=False)
    summary=frame.groupby(['arm','epoch','split'],as_index=False).mean(numeric_only=True).drop(columns='fold');summary.to_csv(root/'summary.csv',index=False)
    comparisons=[]
    for a,b in [('raw_direct','learned_projection'),('fixed_pca','learned_projection'),('raw_direct','fixed_pca')]:comparisons.append(dict(model=a,reference=b,**paired_interval(cohort,risks[a],risks[b])))
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(root/'paired_comparisons.csv',index=False)
    text='# Raw/PCA pathology aggregation controls\n\n'
    text+='Ten new training fits completed on the saved v8 five folds; original learned-projection risks are reused unchanged from test35. '
    text+='Same721 patients/251 events, raw EAGLE Top25 Virchow2 CLS1280, seed123, fixed30epochs, no early stopping.\n\n'
    text+='## Epoch5 and fixed epoch30\n\n'+summary[summary.epoch.isin([5,30])].to_markdown(index=False,floatfmt='.4f')+'\n\n'
    text+='## Conditional paired endpoint differences\n\n'+comparisons.to_markdown(index=False,floatfmt='.4f')+'\n\n'
    text+='## Capacity and projection controls\n\n'
    counts=[]
    for arm in ['raw_direct','fixed_pca']:
        audit=json.loads((root/arm/'audit.json').read_text())[0];counts.append({k:audit[k] for k in ['arm','total_trainable','downstream_trainable','reference_downstream']})
    text+=pd.DataFrame(counts).to_markdown(index=False)+'\n\n'
    text+='Raw1280 uses Attention hidden51 and post hidden102 to match downstream parameter budget within1%; its head is therefore not identical to the512-dimensional models. '
    text+='Fixed PCA uses Attention hidden128/post256, identical downstream architecture/initial weights to the original learned projection. '
    text+='PCA fits training patients only,512 components, centered, unwhitened, randomized SVD seed123. No feature Z-score or L2 normalization, no ReLU after PCA. '
    text+='The learned baseline retains its Linear/ReLU projection. Thus coordinate systems, activation distributions and optimization differ as well as projection trainability. '
    text+='All methods have the same patient-order/risk-set schedule; different tensor widths consume different dropout masks despite the common seed.\n\n'
    text+='## Interpretation limits\n\n'
    text+='Compare both late degradation and absolute discrimination at early epochs. Better epoch30 performance does not establish improvement over early stopping or an information upper bound. '
    text+='PCA explained variance is input variance, not DFS information retained. A negative result cannot prove the raw features lack additional prognosis information. '
    text+='One seed, repeatedly explored cohort and multiple nominal comparisons; patient bootstrap excludes training and selection uncertainty. '
    text+='No PCA-adapter/D condition or teacher/student method is selected or trained here; main-flow files stay unchanged.\n'
    (root/'report.md').write_text(text)
    (root/'verification.json').write_text(json.dumps(dict(new_metric_rows_verified=checked,folds=5,patients=721,training_fits=10,checkpoint_inference_replayed=True,pca_training_only=True,learned_baseline_unchanged=True),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged changes; publication withheld')
    files=[p for p in HERE.glob('*') if p.suffix in {'.py','.md'}]
    files += [p for p in root.rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.md'}]
    assert all(p.stat().st_size<1024*1024 for p in files)
    subprocess.run(['git','add','-f','--',*[str(p.relative_to(ROOT)) for p in files]],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines();assert set(staged)==set(str(p.relative_to(ROOT)) for p in files)
    subprocess.run(['git','commit','-m','Add raw and training-only PCA pathology aggregation controls'],cwd=ROOT,check=True)
    subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.postBuffer=1048576','-c','http.lowSpeedLimit=1','-c','http.lowSpeedTime=30','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2))
    print('All controls verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
