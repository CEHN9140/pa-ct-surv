"""Five detached outer-fold GPU workers, each executes the fixed seeds sequentially."""
import argparse,os,subprocess,sys,time
from unified import *

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args();logs=HERE51/'logs';logs.mkdir(exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/tmp/pact51_suite_mpl')
 if a.supervise:
  jobs=[]
  for fold in range(5):
   with (HERE51/f'fold_{fold}.log').open('w',buffering=1) as log:p=subprocess.Popen([sys.executable,'-u',str(HERE51/'run.py'),'--fold',str(fold)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   jobs.append((fold,p))
  dump(HERE51/'status.json',dict(state='running',supervisor_pid=os.getpid(),seeds=SEEDS,jobs=[dict(fold=k,pid=p.pid) for k,p in jobs]))
  codes={str(k):p.wait() for k,p in jobs}
  if any(codes.values()):dump(HERE51/'status.json',dict(state='worker_failed',exit_codes=codes));return
  with (logs/'finish.log').open('w') as log:code=subprocess.call([sys.executable,str(HERE51/'finish.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  dump(HERE51/'status.json',dict(state='completed' if code==0 else 'verification_failed',exit_codes=codes,finish_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z'),pushed=False));return
 for p in [HERE51/'smoke/fold_0/complete.json',HERE51/'smoke_reuse/complete.json']:assert p.exists(),str(p)
 for p in ['47_learning_curve','50_cox_probability_kd']:assert json.loads((ROOT/'tests'/p/'results/verification.json').read_text())['complete']
 with (HERE51/'launch.lock').open('x') as lock:lock.write('One suite; inspect status/logs before restart.\n')
 dump(HERE51/'experiment_config.json',dict(seeds=SEEDS,methods=METHODS,student_noKD_alias='ct_deepsurv',lr=1e-4,weight_decay=5e-4,dropout=.25,max_epochs=30,patience=10,cox_batch_size=32,kd_weight=10,kd_temperature=8,teacher_alignment=10,patient_folds='unchanged v8,721 patients/251 events',inner_split='fixed47n100 FIT/STOP shared by all seeds',deterministic_readers='PA mean Ridge and CT Ridge, one fit per outer fold, not3 independent fits',initialization='public fixed features/new weights; no downstream unimodal warm-start',reuse_seed123=['pa_abmil','ct_deepsurv','teacher_pamt','student_mse','student_kl'],source_sha256={p.name:sha(p) for p in HERE51.glob('*.py')}))
 with (logs/'supervisor.log').open('w') as log:p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print('Background supervisor PID:',p.pid,flush=True)
if __name__=='__main__':main()
