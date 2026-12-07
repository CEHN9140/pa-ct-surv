import argparse,os,subprocess,time
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact64_mpl')
    if a.supervise:
        jobs=[]
        for arm in ARMS:
            with (HERE/'logs'/f'{arm}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--arm',arm],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            jobs.append((arm,p))
        dump(HERE/'status.json',dict(state='training',device='cuda',supervisor_pid=os.getpid(),
             total_fits=45,workers={arm:p.pid for arm,p in jobs}))
        codes={arm:p.wait() for arm,p in jobs}
        if any(codes.values()):
            dump(HERE/'status.json',dict(state='failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as out:
            code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'summary_failed',device='cuda',
             total_fits=45,exit_codes=codes,finish_exit_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))
        return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    c,x,g=inputs();cfg=config()
    cfg.update(gpu=torch.cuda.get_device_name(),n_patients=len(c),n_events=int(c.event.sum()),
               ct_groups={k:len(v) for k,v in g.items()},parallel_workers=9,total_fits=45,
               separate='independent pooling of Q and H, concatenate 512, MLP512->256->128->1',
               token_concat='paired cat[Q,H] 512 -> Linear256/ReLU/Dropout -> pooling -> MLP256->128->1',
               residual='LN(Q+Dropout(H)); LN(U+FFN(U)); pooling -> MLP256->128->1; FFN256->512->256')
    with (HERE/'launch.lock').open('x') as f:f.write('Check status before any restart\n')
    dump(HERE/'experiment_config.json',cfg)
    with (HERE/'logs/supervisor.log').open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
            cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('GPU supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
