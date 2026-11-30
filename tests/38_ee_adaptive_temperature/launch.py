import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
from run import ARMS


def main():
    if (HERE/'status.json').exists():raise FileExistsError('Suite already launched')
    for arm in ARMS:
        if (HERE/'results'/arm).exists() or (HERE/'logs'/f'{arm}.log').exists():raise FileExistsError(arm)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    jobs=[(arm,subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--arm',arm],cwd=ROOT,env=env)) for arm in ARMS]
    while True:
        (HERE/'status.json').write_text(json.dumps([dict(arm=arm,pid=p.pid,exit_code=p.poll(),status='running' if p.poll() is None else ('complete' if p.returncode==0 else 'failed')) for arm,p in jobs],indent=2))
        if all(p.poll() is not None for _,p in jobs):break
        time.sleep(5)
    if any(p.returncode for _,p in jobs):raise SystemExit('One or more runs failed; publication withheld')
    subprocess.run([sys.executable,'-u',str(HERE/'finish.py')],cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
