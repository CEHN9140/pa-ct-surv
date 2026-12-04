import argparse,subprocess,os,time,traceback
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact58_mpl')
    if a.supervise:
        jobs=[]
        for fold in range(5):
            with (HERE/'logs'/f'fold_{fold}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'train.py'),'--fold',str(fold)],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            jobs.append((fold,p))
        dump(HERE/'status.json',dict(state='training',device='cuda',supervisor_pid=os.getpid(),
            workers={str(f):p.pid for f,p in jobs},new_training_fits=10,reused_model_folds=10))
        codes={str(f):p.wait() for f,p in jobs}
        if any(codes.values()):dump(HERE/'status.json',dict(state='training_failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as out:
            code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'verification_failed',device='cuda',
            exit_codes=codes,finish_exit_code=code,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')));return
    c,x,groups=inputs();references={}
    for variant,source in SOURCES.items():
        cfg=yaml.safe_load((Path(source['results'])/'run_config.yaml').read_text())
        for key,value in [('device','cuda'),('seed',123),('dropout',.25),('lr',1e-4),('weight_decay',5e-4),
                          ('num_epochs',30),('patience',10),('alignment_weight',0. if variant=='C' else 10.)]:
            assert cfg[key]==value,(variant,key)
        assert cfg['cohort_sha256']==sha(COHORT) and cfg['feature_sha256']==sha(FEATURES)
        assert cfg['fusion_type']=='crossattention' and cfg['pa_model']=='abmil' and not cfg['pa_l2_normalize']
        assert cfg['alignment_topk']==2 and cfg['radiomics_grouping']=='class' and cfg['batch_size']==32
        for fold in range(5):assert (Path(source['checkpoints'])/f'fold_{fold}/best_model.pth').exists()
        references[variant]=dict(source,config_sha256=sha(Path(source['results'])/'run_config.yaml'),
                                  metrics_sha256=sha(Path(source['results'])/'metrics.csv'))
    dump(HERE/'references.json',references)
    dump(HERE/'experiment_config.json',dict(variants={v:config(v) for v in ['A','B','C','D']},
        new_training_fits=10,reused_model_folds=10,patient_count=721,events=251,
        ct_groups={k:len(v) for k,v in groups.items()},cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES)))
    with (HERE/'launch.lock').open('x') as f:f.write('Inspect status before restart\n')
    with (HERE/'logs/supervisor.log').open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
            cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('Teacher path GPU supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
