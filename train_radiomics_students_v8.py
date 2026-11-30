"""Parallel v8 Radiomics students distilled from the PAMT weight-10 teacher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
TEACHER=ROOT/'results/pact_v8/pact_radiomics/eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4_pamtalignk2_w10'
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
WEIGHTS=(.3,1.,5.,10.)


def commands(temperature_sweep=False):
    for mode in (('listwise_kd',) if temperature_sweep else ('listwise_kd','mse')):
        for value in ((.5,2.,4.,8.) if temperature_sweep else WEIGHTS):
            weight=10. if temperature_sweep else value
            temperature=value if temperature_sweep else 1.
            name=f'radiomics_pamtw10_teacher_deepsurv_{mode}_akd{weight:g}_lr1e-4_seed123'
            if temperature_sweep:name+=f'_t{temperature:g}'
            result=ROOT/'results/pact_v8/ct_student_radiomics'/name
            checkpoint=ROOT/'checkpoints/pact_v8/ct_student_radiomics'/name
            log=ROOT/'logs/pact_v8/ct_student_radiomics'/f'{name}.log'
            command=[sys.executable,'-u',str(ROOT/'ct_radiomics_train.py'),
                '--cohort_csv',str(COHORT),'--teacher_results',str(TEACHER),
                '--distill_mode',mode,'--alpha_kd',str(weight),'--kd_temperature',str(temperature),'--device','cuda',
                '--num_epochs','30','--patience','10','--lr','1e-4','--weight_decay','5e-4',
                '--batch_size','32','--dropout','.25','--seed','123',
                '--results_root',str(result),'--checkpoint_root',str(checkpoint)]
            yield dict(name=name,mode=mode,weight=weight,temperature=temperature,results=str(result),checkpoints=str(checkpoint),log=str(log),command=command)


def preflight(jobs):
    import torch
    import yaml
    from ct_radiomics_train import load_training_risks,check_output_dirs
    from dataset import load_radiomics_cohort,cv_splits
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    config=yaml.safe_load((TEACHER/'run_config.yaml').read_text())
    assert config['alignment_weight']==10 and config['alignment_topk']==2
    assert config['cohort_sha256']==hashlib.sha256(COHORT.read_bytes()).hexdigest()
    assert json.loads((TEACHER/'completed.json').read_text())['folds']==5
    cohort=load_radiomics_cohort(COHORT)
    for fold,(train,_) in enumerate(cv_splits(cohort)):
        load_training_risks(TEACHER/f'fold_{fold}/train_predictions.csv',cohort.iloc[train])
        assert (ROOT/'checkpoints/pact_v8/pact_radiomics'/TEACHER.name/f'fold_{fold}/best_model.pth').is_file()
    for job in jobs:
        check_output_dirs(job['results'],job['checkpoints'])
        if Path(job['log']).exists():raise FileExistsError(job['log'])
    print(f'Preflight passed: {len(cohort)} patients, completed matched teacher, {len(jobs)} new GPU jobs',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--temperature_sweep',action='store_true')
    options=parser.parse_args()
    jobs=list(commands(options.temperature_sweep));preflight(jobs)
    sweep='pamtw10_temperature' if options.temperature_sweep else 'pamtw10'
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    state=ROOT/'results/pact_v8/ct_student_radiomics'/f'{sweep}_sweep_status.json'
    state.parent.mkdir(parents=True,exist_ok=True)
    processes=[]
    for job in jobs:
        Path(job['log']).parent.mkdir(parents=True,exist_ok=True)
        with open(job['log'],'x',buffering=1) as stream:
            proc=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        job.update(pid=proc.pid,status='running');processes.append((proc,job))
        print(f"Started {job['name']} | PID {proc.pid}",flush=True)
    while True:
        for proc,job in processes:
            code=proc.poll()
            if code is not None:
                job.update(exit_code=code,status='completed' if code==0 else 'failed')
        state.write_text(json.dumps(jobs,indent=2))
        if all(proc.poll() is not None for proc,_ in processes):break
        time.sleep(5)
    if any(proc.returncode for proc,_ in processes):raise SystemExit('One or more students failed; inspect logs')
    import pandas as pd
    summary=[]
    for _,job in processes:
        d=pd.read_csv(Path(job['results'])/'metrics.csv').iloc[:5]
        summary.append(dict(name=job['name'],mode=job['mode'],weight=job['weight'],temperature=job['temperature'],
            **{k:d[k].mean() for k in ['train_cindex','val_cindex','auc_36m','auc_60m']}))
    pd.DataFrame(summary).to_csv(state.parent/f'{sweep}_sweep_summary.csv',index=False)
    print(f'All {len(jobs)} five-fold students completed',flush=True)


if __name__=='__main__':main()
