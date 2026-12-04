import argparse,subprocess,os,time
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact60_mpl')
    if a.supervise:
        jobs=[]
        for fold in range(5):
            with (HERE/'logs'/f'fold_{fold}.log').open('w') as log:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--fold',str(fold)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((fold,p))
        dump(HERE/'status.json',dict(state='running',device='cuda',supervisor_pid=os.getpid(),workers={str(f):p.pid for f,p in jobs}))
        codes={str(f):p.wait() for f,p in jobs}
        if any(codes.values()):dump(HERE/'status.json',dict(state='workers_failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as log:
            code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'analysis_failed',exit_codes=codes,
             finish_exit_code=code,device='cuda',finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')));return
    c,x,g=inputs()
    dump(HERE/'experiment_config.json',dict(arms={arm:config(arm) for arm in ['A','B','C','D']},
        patients=721,events=251,reference_select_fits=30,reference_refit_fits=30,teacher_fits=20,
        auxiliary_weight=1.,margin_cap=1.,same_held_group_pairs_only=True,
        ct_groups={k:len(v) for k,v in g.items()},teacher_structure='Test58-B unchanged'))
    with (HERE/'launch.lock').open('x') as f:f.write('Inspect status before restarting\n')
    with (HERE/'logs/supervisor.log').open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,stdout=log,
                           stderr=subprocess.STDOUT,start_new_session=True)
    print('GPU Test60 supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
