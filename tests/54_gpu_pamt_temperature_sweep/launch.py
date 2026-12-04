"""Three background GPU workers; existing thesis results remain read-only."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from run import HERE,ROOT,TEACHER,STUDENT,WEIGHTS,TEMPERATURES,tag


def dump(path,value):
    p=Path(path);temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False));temp.replace(p)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    logs=HERE/'logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact54_mpl')
    if not a.supervise:
        import yaml
        from finish import verify
        for kind,folder in [('pamt',TEACHER),('temperature',STUDENT)]:
            verify(folder)
            config=yaml.safe_load((folder/'run_config.yaml').read_text())
            assert config['device']=='cuda' and config['seed']==123
            assert config['lr']==1e-4 and config['weight_decay']==5e-4
            if kind=='pamt':assert config['alignment_weight']==10 and config['alignment_topk']==2
            else:assert config['kd_temperature']==8 and config['alpha_kd']==10 and Path(config['teacher_results'])==TEACHER
        dump(HERE/'references.json',{kind:dict(path=str(folder),
            metrics_sha256=hashlib.sha256((folder/'metrics.csv').read_bytes()).hexdigest(),
            config_sha256=hashlib.sha256((folder/'run_config.yaml').read_bytes()).hexdigest())
            for kind,folder in [('pamt',TEACHER),('temperature',STUDENT)]})
        dump(HERE/'experiment_config.json',dict(device='cuda',seed=123,pamt_weights=[0,.1,1,5,10,20],
            kl_temperatures=[.5,1,2,4,8,16],pamt_topk=2,kd_weight=10,student_teacher=str(TEACHER),
            new_configurations=10,new_fits=50,selection='Outer Val C-index, not nested',
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}))
        with (HERE/'launch.lock').open('x') as f:f.write('One suite; inspect status before restart.\n')
        with (logs/'supervisor.log').open('w') as out:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
                cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        print('GPU parameter sweep supervisor PID:',p.pid,flush=True);return
    pending=[('pamt',x) for x in WEIGHTS]+[('temperature',x) for x in TEMPERATURES]
    running={};codes={}
    def status(state):
        dump(HERE/'status.json',dict(state=state,device='cuda',supervisor_pid=os.getpid(),
            running={k:v.pid for k,v in running.items()},pending=[tag(k,v) for k,v in pending],
            exit_codes=codes,updated=time.strftime('%Y-%m-%d %H:%M:%S%z')))
    while pending or running:
        while pending and len(running)<3:
            kind,value=pending.pop(0);name=tag(kind,value)
            with (logs/f'{name}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--kind',kind,'--value',str(value)],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            running[name]=p
        status('training');time.sleep(5)
        for name,p in list(running.items()):
            if p.poll() is not None:codes[name]=p.returncode;del running[name]
    if any(codes.values()):status('training_failed');return
    with (logs/'finish.log').open('w') as out:
        code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
    status('completed' if code==0 else 'verification_failed')


if __name__=='__main__':main()
