import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    state=HERE/'status.json'
    if state.exists():raise FileExistsError('Already launched; inspect existing jobs')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0')
    jobs=[]
    for study in ['pathology','teacher']:
        stream=(HERE/f'{study}.log').open('x',buffering=1)
        process=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--study',study],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        jobs.append((study,process,stream))
    while True:
        statuses=[dict(study=name,pid=p.pid,status='running' if p.poll() is None else ('complete' if p.returncode==0 else 'failed')) for name,p,_ in jobs]
        state.write_text(json.dumps(dict(status='running',jobs=statuses),indent=2))
        if all(p.poll() is not None for _,p,_ in jobs):break
        time.sleep(5)
    for _,_,stream in jobs:stream.close()
    if any(p.returncode for _,p,_ in jobs):
        state.write_text(json.dumps(dict(status='failed',jobs=statuses),indent=2));raise RuntimeError('Failed study; publication withheld')
    try:subprocess.run([sys.executable,'-u',str(HERE/'finish.py')],cwd=ROOT,env=env,check=True)
    except Exception:
        state.write_text(json.dumps(dict(status='verification_or_publication_failed',jobs=statuses),indent=2));raise
    state.write_text(json.dumps(dict(status='complete',pushed=True,jobs=statuses),indent=2))


if __name__=='__main__':main()
