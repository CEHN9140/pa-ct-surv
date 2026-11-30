"""Parallel diagnostic suite; verify and publish only after every job succeeds."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    if (HERE/'status.json').exists():raise FileExistsError('Already launched')
    commands=[(f'crossfit_fold_{fold}',[sys.executable,'-u',str(HERE/'crossfit.py'),'--fold',str(fold)]) for fold in range(5)]
    commands += [(f'meanpool_{head}',[sys.executable,'-u',str(HERE/'low_capacity.py'),'--head',head]) for head in ['linear','mlp']]
    commands += [('pair_audit',[sys.executable,'-u',str(HERE/'pair_audit.py')])]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    jobs=[(name,subprocess.Popen(cmd,cwd=ROOT,env=env)) for name,cmd in commands]
    while True:
        status=[dict(task=name,pid=p.pid,exit_code=p.poll(),status='running' if p.poll() is None else ('complete' if p.returncode==0 else 'failed')) for name,p in jobs]
        (HERE/'status.json').write_text(json.dumps(status,indent=2))
        if all(p.poll() is not None for _,p in jobs):break
        time.sleep(5)
    if any(p.returncode for _,p in jobs):raise SystemExit('A diagnostic failed; publication withheld')
    subprocess.run([sys.executable,'-u',str(HERE/'finish.py')],cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
