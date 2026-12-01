"""One prototype worker + five outer-fold offset/recovery workers on GPU0."""
import argparse,os,subprocess,sys,time
from support import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
 logs=HERE/'logs';logs.mkdir(exist_ok=True)
 if a.supervise:
  jobs=[];env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
  for name,args in [('A',['prototypes.py']),*[(f'BC_fold_{k}',['offset_transfer.py','--fold',str(k)]) for k in range(5)]]:
   with (logs/f'{name}.log').open('w',buffering=1) as log:
    p=subprocess.Popen([sys.executable,'-u',str(HERE/args[0]),*args[1:]],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   jobs.append((name,p))
  dump(HERE/'status.json',dict(state='running',supervisor_pid=os.getpid(),started_at=time.strftime('%Y-%m-%d %H:%M:%S%z'),jobs=[dict(study=n,pid=p.pid,log=str(logs/f'{n}.log')) for n,p in jobs]))
  codes={n:p.wait() for n,p in jobs}
  if any(codes.values()):dump(HERE/'status.json',dict(state='failed',exit_codes=codes));return
  code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env)
  dump(HERE/'status.json',dict(state='completed' if code==0 else 'verification_failed',exit_codes=codes,finish_exit_code=code,pushed=False,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))
  return
 # Require genuine smoke completion before launching any scientific run.
 for p in [HERE/'smoke/A/complete.json',HERE/'smoke/BC/fold_0/complete.json',HERE/'smoke/BC/fold_0/C/complete.json']:assert p.exists(),f'Smoke pending: {p}'
 with (HERE/'launch.lock').open('x') as lock:lock.write('Inspect status/logs before restarting.\n')
 c,u,x=inputs();dump(HERE/'experiment_config.json',dict(seed=123,cohort_sha256=sha(COHORT),uni_cohort_sha256=sha(UNI),radiomics_sha256=sha(FEATURE),patients=721,events=251,outer_folds=5,inner_crossfit_folds=3,prototype_k=16,patch_cap_per_training_patient=128,prototype_metric='raw UNI Euclidean',max_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,initialization='new downstream weights; never project unimodal warm-start',A_selection='outer validation C-index; existing exploratory v8 rule',B_selection='inner FIT/STOP; STOP also excluded from all selector-base fits',C_selection='Ridge alpha by inner target MSE; DFS Ridge-Cox alpha by inner C-index',known_limits='Global CT X-only filtering; repeated cohort exploration; conditional bootstrap; recovery-reader CV does not regenerate OOF targets in every reader split',source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
 with (logs/'supervisor.log').open('w') as log:
  p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print('Detached supervisor PID:',p.pid,flush=True)
if __name__=='__main__':main()
