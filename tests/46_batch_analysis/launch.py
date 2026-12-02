"""Detached coordinator: batch diagnostics first, then47/48 studies, no git writes."""
import argparse,os,subprocess,sys,time
from shared import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args();logs=HERE/'logs';logs.mkdir(exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/pact46_mpl')
 if a.supervise:
  # The current read-only batch run is reused only after its completion marker exists.
  if not (HERE/'results/complete.json').exists():
   with (logs/'batch_analysis.log').open('w') as f:code=subprocess.call([sys.executable,'-u',str(HERE/'analyze.py')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
   if code:dump(HERE/'suite_status.json',dict(state='batch_analysis_failed',exit_code=code));return
  jobs=[]
  for study in ['47_learning_curve','48_survival_objective']:
   for fold in range(5):
    path=ROOT/'tests'/study;log=path/f'fold_{fold}.log'
    with log.open('w',buffering=1) as f:p=subprocess.Popen([sys.executable,'-u',str(path/'run.py'),'--fold',str(fold)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    jobs.append((study,fold,p))
  dump(HERE/'suite_status.json',dict(state='running',supervisor_pid=os.getpid(),jobs=[dict(study=s,fold=k,pid=p.pid) for s,k,p in jobs]))
  codes={f'{s}/fold_{k}':p.wait() for s,k,p in jobs}
  if any(codes.values()):dump(HERE/'suite_status.json',dict(state='worker_failed',exit_codes=codes));return
  for study in ['47_learning_curve','48_survival_objective']:
   with (logs/f'{study}_finish.log').open('w') as f:code=subprocess.call([sys.executable,str(ROOT/'tests'/study/'finish.py')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
   if code:dump(HERE/'suite_status.json',dict(state='verification_failed',study=study,exit_code=code));return
  with (logs/'strict47_PH.log').open('w') as f:code=subprocess.call([sys.executable,str(HERE/'analyze.py'),'--strict47'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
  dump(HERE/'suite_status.json',dict(state='completed' if code==0 else 'PH_followup_failed',finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z'),exit_codes=codes,strict_PH_code=code,pushed=False));return
 for path in [ROOT/'tests/47_learning_curve/smoke/fold_0/complete.json',ROOT/'tests/48_survival_objective/smoke/fold_0/complete.json']:assert path.exists(),str(path)
 with (HERE/'launch.lock').open('x') as f:f.write('One coordinator; inspect status before restarting.\n')
 c,_,x,_=data();dump(HERE/'suite_config.json',dict(patients=721,events=251,seed=123,lr=1e-4,weight_decay=5e-4,dropout=.25,cox_group=32,cox_large_group=128,cuts=[24,60],horizon=60,collection_counts=c.source_batch.value_counts().to_dict(),source_audit_sha256=sha(ROOT/'data/pact_v8/eagle_top25/split_audit.csv'),initialization='new downstream weights; fixed public patch features; no project unimodal warm-start',phase='46 first;47 and48 independent; strict PH followup from full-size inner-selected47 risks',source_sha256={str(p.relative_to(ROOT)):sha(p) for name in ['46_batch_analysis','47_learning_curve','48_survival_objective'] for p in (ROOT/'tests'/name).glob('*.py')}))
 with (logs/'supervisor.log').open('w') as f:p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 print('Background coordinator PID:',p.pid,flush=True)
if __name__=='__main__':main()
