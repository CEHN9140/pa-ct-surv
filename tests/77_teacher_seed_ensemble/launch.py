import argparse,os,subprocess,time
from protocol import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');args=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact77_mpl')
    if args.supervise:
        jobs=[]
        for seed in SEEDS:
            for fold in range(5):
                name=f'seed{seed}_fold{fold}'
                with (HERE/'logs'/f'{name}.log').open('w') as out:
                    p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--seed',str(seed),'--fold',str(fold)],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
                jobs.append((name,p))
        dump(HERE/'status.json',dict(state='training',device='cuda',supervisor_pid=os.getpid(),new_fits=30,new_outer_models=15,reused_folds=0,workers={n:p.pid for n,p in jobs}))
        codes={n:p.wait() for n,p in jobs}
        if any(codes.values()):dump(HERE/'status.json',dict(state='failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as out:code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'summary_failed',new_fits=30,new_outer_models=15,
            device='cuda',exit_codes=codes,finish_exit_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))
        if code==0:
            with (HERE/'logs/audit.log').open('w') as out:code=subprocess.call([sys.executable,str(HERE/'audit.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            dump(HERE/'audit_status.json',dict(exit_code=code))
        return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    assert json.loads((HERE/'gpu_preflight.json').read_text())['passed']
    c,x,_=inputs();cfg=config()
    dependencies=['tests/65_token_concat_max_pamt/models.py','tests/64_cross_fusion_pooling/models.py','model/radiomics.py','loss/survival_loss.py','loss/pamt_alignment.py','dataset.py','pact_train.py']
    cfg.update(dependency_sha256={p:sha(ROOT/p) for p in dependencies},gpu=torch.cuda.get_device_name(),parallel_workers=15,new_fits=30,reused_folds=0,n_patients=len(c),n_events=int(c.event.sum()))
    with (HERE/'launch.lock').open('x') as f:f.write('30 new fits,15 paired phase workers; check status before restarting\n')
    dump(HERE/'experiment_config.json',cfg)
    dump(HERE/'partition_manifest.json',{str(f):roles_info(c,f) for f in range(5)})
    with (HERE/'logs/supervisor.log').open('w') as out:p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('GPU supervisor PID:',p.pid,flush=True)
if __name__=='__main__':main()
