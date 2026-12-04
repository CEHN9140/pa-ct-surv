"""Dependency-aware GPU rerun, without importing any old fitted checkpoints."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
METHODS=['E01','E02','E10','E03','E04','E06','E07','E08','E09','E05','E11']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    logs=HERE/'logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact_thesis_gpu_mpl')
    if not a.supervise:
        with (HERE/'launch.lock').open('x') as f:f.write('GPU unified rerun; inspect status before restart.\n')
        with (logs/'supervisor.log').open('w') as out:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
                cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        print('GPU thesis supervisor PID:',p.pid,flush=True);return
    pending=METHODS.copy();running={};codes={}
    def status(state):
        temp=HERE/'status.tmp'
        temp.write_text(json.dumps(dict(state=state,device='cuda',supervisor_pid=os.getpid(),
            running={k:v.pid for k,v in running.items()},pending=pending,exit_codes=codes,
            updated=time.strftime('%Y-%m-%d %H:%M:%S%z')),indent=2))
        temp.replace(HERE/'status.json')
    while pending or running:
        for m in pending.copy():
            deps=['E01','E02'] if m=='E05' else ['E10'] if m=='E11' else []
            # Comparison code uses the newly generated teacher configuration only.
            if m in ['E03','E04','E06','E07','E08','E09'] and not (HERE.parent/'03_病理CT教师/结果/run_config.yaml').exists():continue
            if any(codes.get(k)!=0 for k in deps):continue
            if len(running)>=4:break
            with (logs/f'{m}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),'--method',m],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            running[m]=p;pending.remove(m)
        status('training')
        if pending and not running:
            status('blocked_by_failed_dependency');return
        time.sleep(5)
        for m,p in list(running.items()):
            if p.poll() is not None:codes[m]=p.returncode;del running[m]
    if any(codes.values()):status('training_failed');return
    with (logs/'finish.log').open('w') as out:
        code=subprocess.call([sys.executable,str(HERE/'finish.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
    status('completed' if code==0 else 'verification_failed')


if __name__=='__main__':main()
