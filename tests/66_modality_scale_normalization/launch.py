import argparse,os,subprocess,time
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact66_mpl')
    if a.supervise:
        jobs=[]
        for arm in ARMS:
            with (HERE/'logs'/f'{arm}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--arm',arm],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            jobs.append((arm,p))
        dump(HERE/'status.json',dict(state='training',device='cuda',supervisor_pid=os.getpid(),
             total_fits=20,workers={arm:p.pid for arm,p in jobs}))
        codes={arm:p.wait() for arm,p in jobs}
        if any(codes.values()):
            dump(HERE/'status.json',dict(state='failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as out:
            code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'summary_failed',device='cuda',
             total_fits=20,exit_codes=codes,finish_exit_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))
        if code==0:
            with (HERE/'logs/audit.log').open('w') as out:
                audit_code=subprocess.call([sys.executable,str(HERE/'audit.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            dump(HERE/'audit_status.json',dict(exit_code=audit_code))
            if audit_code==0:
                with (HERE/'logs/publish.log').open('w') as out:
                    subprocess.call([sys.executable,str(HERE/'publish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    c,x,g=inputs();cfg=config()
    cfg.update(gpu=torch.cuda.get_device_name(),n_patients=len(c),n_events=int(c.event.sum()),
               ct_groups={k:len(v) for k,v in g.items()},parallel_workers=4,total_fits=20,
               settings={arm:dict(pre_attention=a,pre_concat=b) for arm,(a,b) in SETTINGS.items()})
    from models import SOURCE
    cfg['shared_model_sha256']=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    with (HERE/'launch.lock').open('x') as f:f.write('Check status before any restart\n')
    dump(HERE/'experiment_config.json',cfg)
    with (HERE/'logs/supervisor.log').open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
            cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('GPU supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
