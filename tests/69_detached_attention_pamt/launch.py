import argparse,os,subprocess,time
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact69_mpl')
    if a.supervise:
        jobs=[]
        for arm in ARMS:
            for fold in range(5):
                job=f'{arm}_fold{fold}'
                with (HERE/'logs'/f'{job}.log').open('w') as out:
                    p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--arm',arm,'--fold',str(fold)],
                        cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
                jobs.append((job,p))
        dump(HERE/'status.json',dict(state='training',device='cuda',supervisor_pid=os.getpid(),
             new_fits=5,reused_folds=10,workers={arm:p.pid for arm,p in jobs}))
        codes={arm:p.wait() for arm,p in jobs}
        if any(codes.values()):
            dump(HERE/'status.json',dict(state='failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as out:
            code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'summary_failed',device='cuda',
             new_fits=5,reused_folds=10,exit_codes=codes,finish_exit_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))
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
    assert json.loads((HERE/'gpu_preflight.json').read_text())['passed']
    c,x,g=inputs();cfg=config()
    cfg.update(gpu=torch.cuda.get_device_name(),n_patients=len(c),n_events=int(c.event.sum()),
               ct_groups={k:len(v) for k,v in g.items()},parallel_workers=5,new_fits=5,reused_folds=10,
               settings={arm:dict(topk=k,alignment_weight=w) for arm,(k,w) in SETTINGS.items()})
    from models import SOURCE
    cfg['shared_model_sha256']=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    refs={}
    for name,(folder,arm) in REFERENCES.items():
        base=ROOT/'tests'/folder
        assert json.loads((base/'audit.json').read_text())['complete']
        previous=json.loads((base/'experiment_config.json').read_text())
        for key in ('seed','lr','weight_decay','dropout','num_epochs','patience','batch_size',
                    'cox_batch_size','cohort_sha256','feature_sha256'):assert cfg[key]==previous[key],(name,key)
        refs[name]=dict(source=folder,arm=arm,checkpoints={},metrics={})
        for fold in range(5):
            cp=base/'checkpoints'/arm/f'fold_{fold}'/'best_model.pth'
            mp=base/'results'/arm/f'fold_{fold}'/'metrics.json'
            refs[name]['checkpoints'][str(fold)]=hashlib.sha256(cp.read_bytes()).hexdigest()
            refs[name]['metrics'][str(fold)]=hashlib.sha256(mp.read_bytes()).hexdigest()
    dump(HERE/'references.json',refs)
    with (HERE/'launch.lock').open('x') as f:f.write('Check status before any restart\n')
    dump(HERE/'experiment_config.json',cfg)
    with (HERE/'logs/supervisor.log').open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
            cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('GPU supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
