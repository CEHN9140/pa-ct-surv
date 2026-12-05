import argparse,os,subprocess,time
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact61_mpl')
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
            device='cuda',finish_exit_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')));return
    c,x,g=inputs()
    dump(HERE/'experiment_config.json',dict(arms={v:config(v) for v in ['A','B','C','D','P_only','CT_only']},
        patients=721,events=251,teacher_fits=20,independent_reference_fits=10,
        ct_head_reads='exact post-V/output affine feature entering fusion',
        fused_structure='Test58-B unchanged',ct_groups={k:len(v) for k,v in g.items()}))
    with (HERE/'launch.lock').open('x') as f:f.write('Inspect status before restart\n')
    with (HERE/'logs/supervisor.log').open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('GPU Test61 supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
