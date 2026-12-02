"""Detached two-study coordinator. No automatic Git operations."""
import argparse,os,subprocess,sys,time
from common import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args();logs=HERE49/'logs';logs.mkdir(exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/pact49_suite_mpl')
 if a.supervise:
  jobs=[]
  for name in ['49_stratified_cox','50_cox_probability_kd']:
   for fold in range(5):
    folder=ROOT/'tests'/name
    with (folder/f'fold_{fold}.log').open('w',buffering=1) as log:p=subprocess.Popen([sys.executable,'-u',str(folder/'run.py'),'--fold',str(fold)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    jobs.append((name,fold,p))
  dump(HERE49/'suite_status.json',dict(state='running',supervisor_pid=os.getpid(),jobs=[dict(study=n,fold=k,pid=p.pid) for n,k,p in jobs]))
  codes={f'{n}/fold_{k}':p.wait() for n,k,p in jobs}
  if any(codes.values()):dump(HERE49/'suite_status.json',dict(state='worker_failed',exit_codes=codes));return
  for name in ['49_stratified_cox','50_cox_probability_kd']:
   with (logs/f'{name}_finish.log').open('w') as log:code=subprocess.call([sys.executable,str(ROOT/'tests'/name/'finish.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   if code:dump(HERE49/'suite_status.json',dict(state='verification_failed',study=name,exit_code=code));return
  dump(HERE49/'suite_status.json',dict(state='completed',finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z'),exit_codes=codes,pushed=False));return
 for name in ['49_stratified_cox','50_cox_probability_kd']:assert (ROOT/'tests'/name/'smoke/fold_0/complete.json').exists(),name
 assert json.loads((ROOT/'tests/47_learning_curve/results/verification.json').read_text())['complete']
 with (HERE49/'launch.lock').open('x') as f:f.write('Inspect suite_status/logs before restarting.\n')
 dump(HERE49/'suite_config.json',dict(seed=123,lr=1e-4,weight_decay=5e-4,dropout=.25,max_epochs=30,patience=10,cohort='unchanged v8,721 patients/251 events',stratified_group=128,student_group=32,teacher_source='test47 joint PAMT10 select/refit; no outerVal epoch selection',probability_cuts=[24,60],probability_weights=[1,10],student_controls=['cox_only','mse10','listwise10_T8'],baseline_refresh='own train-only Breslow before every epoch and final eval, detached',stratified_selection='within-known-batch STOP concordance for both arms',student_selection='global STOP concordance',initialization='new networks; no project unimodal warm-start',source_sha256={str(p.relative_to(ROOT)):sha(p) for name in ['49_stratified_cox','50_cox_probability_kd'] for p in (ROOT/'tests'/name).glob('*.py')}))
 with (logs/'supervisor.log').open('w') as log:p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print('Background supervisor PID:',p.pid,flush=True)
if __name__=='__main__':main()
