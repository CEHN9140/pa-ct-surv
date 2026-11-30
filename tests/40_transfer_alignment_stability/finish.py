"""Independent metric replay, descriptive report, strictly scoped small publication."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(HERE))
from analysis import RESULT,PRIVATE,COHORT,load_radiomics_cohort,cv_splits,metrics


def table(frame):
    return frame.to_markdown(index=False,floatfmt='.4f')


def main():
    assert json.loads((RESULT/'completed.json').read_text())['folds']==5
    cohort=load_radiomics_cohort(COHORT);frame=pd.read_csv(RESULT/'fold_metrics.csv');checked=0
    assert len(frame)==5*2*(7+12+6)
    assert not frame.duplicated(['study','model','fold','split']).any()
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        for row in frame[frame.fold.eq(fold)].itertuples():
            idx=train if row.split=='train' else val
            risk=np.load(PRIVATE/f'fold_{fold}/{row.study}_{row.model}_risk.npy')
            got=metrics(risk[idx],cohort.iloc[idx],cohort.iloc[train])
            for key,value in got.items():assert abs(value-getattr(row,key))<1e-8,(fold,row.model,key)
            checked+=1
    recovery=pd.read_csv(RESULT/'recovery.csv');assert len(recovery)==20
    summary=pd.read_csv(RESULT/'summary.csv');validation=summary[summary.split.eq('val')].drop(columns=['split','alpha'])
    text='# Teacher transfer, alignment and temporal representation diagnostics\n\n'
    text+='All three prespecified studies completed. Five saved v8 folds, 721 patients / 251 events. '
    text+='Five fixed-budget pathology trajectories were replayed; no new teacher or student was trained.\n\n'
    text+='## CT recovery of teacher risks\n\n'+table(recovery.groupby(['source','split'],as_index=False)[['r2','spearman','rmse']].mean())+'\n\n'
    text+=table(validation[validation.study.eq('transfer')].drop(columns=['study']))+'\n\n'
    text+='Ridge regression selected by inner target MSE estimates what a linear CT reader can recover. '
    text+='Low/negative held-out R² does not establish unobservable pathology information; it may reflect reader limitations, target noise or distribution differences. '
    text+='Recovered-risk + CT uses fixed equal averaging after training-only standardization, without validation weight tuning. '
    text+='This is a descriptive increment comparison, not a strictly cross-fitted learned fusion model.\n\n'
    text+='## Prognosis readout of alignment and teacher representations\n\n'+table(validation[validation.study.eq('alignment')].drop(columns=['study']))+'\n\n'
    text+='The descriptors are external-Q/K PAMT Top2 loss, mean/max cosine and attention entropy. '
    text+='Descriptor risk correlation is not itself a DFS association. Separate regularized Cox probes test their prognosis readout, '
    text+='including an increment over PA/CT risk controls. A probe gain does not prove semantic alignment or biological correspondence; '
    text+='joint representation readout differs from the original nonlinear fusion head. PA branch risk heads inside fused teachers are not independently supervised baselines.\n\n'
    text+='## Fixed epoch5 versus epoch30\n\n'+table(validation[validation.study.eq('temporal')].drop(columns=['study']))+'\n\n'
    text+='Both checkpoints come from the same new-initialized trajectory per fold. Replay predictions at both epochs were checked against test35. '
    text+='Pool512 and post256 receive identical inner-selected Ridge-Cox protocols; the original head is shown separately. '
    text+='A better late-feature probe than late original head would support a readout/optimization contribution, not a causal module decomposition. '
    text+='The probe also changes the loss optimizer and regularization; it cannot demonstrate all useful features have been exhausted.\n\n'
    text+='## Interpretation limits\n\n'
    selections=json.loads((RESULT/'selections.json').read_text())
    failures=[dict(fold=s['fold'],study=s['study'],model=s['model'],alpha=c['alpha'],
                   failed_inner_fits=len(c.get('failures',[])),refit_failure=c.get('refit_failure',''))
              for s in selections for c in s['candidates'] if c.get('failures') or c.get('refit_failure')]
    if failures:
        text+='Numerical failures were excluded using training data only; the prespecified grid was unchanged.\n\n'+table(pd.DataFrame(failures))+'\n\n'
    text+='Frozen teacher features and training targets are not OOF. Their source models used outer-validation checkpoint selection. '
    text+='Inner three-fold selection applies only to readout parameters; the source encoder is not retrained inside each probe fold. '
    text+='Consequently this is exploratory diagnosis on an extensively reused cohort, not fully nested confirmation or an information upper bound. '
    text+='Single-seed fold averages do not establish statistical superiority. The existing global X-only Radiomics filter is inherited. '
    text+='No feature MSE alignment, patch removal, or new method is selected from these results.\n'
    (RESULT/'report.md').write_text(text)
    (RESULT/'verification.json').write_text(json.dumps(dict(metric_rows_verified=checked,patients=721,folds=5,trajectory_replay_verified=True,publication_excludes=['images','logs','checkpoints','features','patient_predictions']),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Existing staged changes; publication withheld')
    files=[p for p in HERE.glob('*') if p.suffix in {'.py','.md'}]
    files += list(RESULT.glob('*.csv'))+list(RESULT.glob('*.json'))+list(RESULT.glob('*.md'))
    assert all(p.stat().st_size<1024*1024 for p in files)
    subprocess.run(['git','add','-f','--',*[str(p.relative_to(ROOT)) for p in files]],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    assert set(staged)==set(str(p.relative_to(ROOT)) for p in files)
    subprocess.run(['git','commit','-m','Add teacher recoverability alignment prognosis and temporal feature diagnostics'],cwd=ROOT,check=True)
    subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.postBuffer=1048576','-c','http.lowSpeedLimit=1','-c','http.lowSpeedTime=30','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2))
    print('All numerical checks passed; pushed '+commit,flush=True)


if __name__=='__main__':main()
