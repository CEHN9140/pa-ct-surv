"""Detached GPU queues; retain failure codes and finalize aggregate tables."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kind',choices=['topk','patches'],required=True)
    ap.add_argument('--supervise',action='store_true')
    a=ap.parse_args()
    home=HERE if a.kind=='topk' else ROOT/'tests/53_eagle_patch_count_sweep'
    logs=home/'logs'
    logs.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact52_mpl')
    def status(**kw):
        temp=home/'status.tmp'
        temp.write_text(json.dumps(dict(updated=time.strftime('%Y-%m-%d %H:%M:%S%z'),**kw),indent=2))
        temp.replace(home/'status.json')
    if not a.supervise:
        with (home/'launch.lock').open('x') as f:
            f.write('Inspect status and logs before resuming.\n')
        with (logs/'supervisor.log').open('w') as out:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--kind',a.kind,'--supervise'],
                cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'{a.kind} background supervisor PID {p.pid}',flush=True)
        return
    status(state='preparing' if a.kind=='patches' else 'starting',supervisor_pid=os.getpid())
    if a.kind=='patches':
        with (logs/'prepare.log').open('a') as out:
            code=subprocess.call([sys.executable,'-u',str(home/'prepare.py')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        if code:
            status(state='preparation_failed',exit_code=code)
            return
    values=list(range(1,8)) if a.kind=='topk' else [10,50,100,200,500]
    pending=list(values)
    running={}
    codes={}
    while pending or running:
        while pending and len(running)<2:
            value=pending.pop(0)
            with (logs/f'{a.kind}_{value}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--kind',a.kind,'--value',str(value)],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            running[value]=p
        status(state='training',supervisor_pid=os.getpid(),running={str(k):v.pid for k,v in running.items()},pending=pending,exit_codes=codes)
        time.sleep(5)
        for k,p in list(running.items()):
            if p.poll() is not None:
                codes[str(k)]=p.returncode
                del running[k]
    if any(codes.values()):
        status(state='training_failed',exit_codes=codes)
        return
    with (logs/'finish.log').open('w') as out:
        code=subprocess.call([sys.executable,str(HERE/'finish.py'),'--home',str(home)],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
    status(state='completed' if code==0 else 'verification_failed',exit_codes=codes,finish_exit_code=code)


if __name__=='__main__':
    main()
