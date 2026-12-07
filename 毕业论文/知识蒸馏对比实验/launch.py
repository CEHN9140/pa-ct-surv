import argparse,os,subprocess,time
from protocol import *


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    (HERE/'logs').mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/thesis_kd_mpl')
    if a.supervise:
        dump(HERE/'status.json',dict(state='preparing_teacher',supervisor_pid=os.getpid(),device='cuda'))
        with (HERE/'logs/teacher_prepare.log').open('w') as log:
            code=subprocess.call([sys.executable,str(HERE/'prepare.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if code:dump(HERE/'status.json',dict(state='teacher_prepare_failed',exit_code=code));return
        jobs=[]
        for method in METHODS:
            with (HERE/'logs'/f'{method}.log').open('w') as log:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--method',method],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((method,p))
        dump(HERE/'status.json',dict(state='running',device='cuda',supervisor_pid=os.getpid(),workers={k:p.pid for k,p in jobs},student_fits=30))
        codes={name:p.wait() for name,p in jobs}
        if any(codes.values()):dump(HERE/'status.json',dict(state='training_failed',exit_codes=codes));return
        with (HERE/'logs/finish.log').open('w') as log:
            code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        dump(HERE/'status.json',dict(state='completed' if code==0 else 'audit_failed',device='cuda',exit_codes=codes,finish_exit_code=code,
                                  finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')));return
    inputs();source=yaml.safe_load((TEACHER/'结果/run_config.yaml').read_text())
    assert source['device']=='cuda' and source['alignment_topk']==2 and source['alignment_weight']==10.
    assert source['cohort_sha256']==sha(COHORT) and source['feature_sha256']==sha(FEATURES)
    for fold in range(5):assert (TEACHER/'模型与配置'/f'fold_{fold}/best_model.pth').exists()
    dump(HERE/'experiment_config.json',dict(methods={k:config(k) for k in METHODS},students=30,patients=721,events=251,
         teacher_config_sha256=sha(TEACHER/'结果/run_config.yaml'),source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    with (HERE/'launch.lock').open('x') as f:f.write('Inspect status before restarting\n')
    with (HERE/'logs/supervisor.log').open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],cwd=ROOT,env=env,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('Thesis six-method GPU supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
