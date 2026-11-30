"""Run all interventions/diagnostics, then verify, report and publish only when all succeed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
from run_arm import ARMS


def main():
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    if (HERE/'status.json').exists():raise FileExistsError('Suite already launched')
    jobs=[]
    for arm in ARMS:
        if (HERE/'results'/arm).exists() or (HERE/'logs'/f'{arm}.log').exists():raise FileExistsError(arm)
    for arm in ARMS:
        proc=subprocess.Popen([sys.executable,'-u',str(HERE/'run_arm.py'),'--arm',arm],env=env,cwd=HERE.parents[1]);jobs.append((arm,proc))
    with (HERE/'existing_analysis.log').open('x') as stream:
        proc=subprocess.Popen([sys.executable,'-u',str(HERE/'analyze_existing.py')],env=env,cwd=HERE.parents[1],stdout=stream,stderr=subprocess.STDOUT)
    jobs.append(('existing_analysis',proc))
    while True:
        status=[dict(task=arm,pid=p.pid,exit_code=p.poll(),status='running' if p.poll() is None else ('complete' if p.returncode==0 else 'failed')) for arm,p in jobs]
        (HERE/'status.json').write_text(json.dumps(status,indent=2))
        if all(p.poll() is not None for _,p in jobs):break
        time.sleep(5)
    if any(p.returncode for _,p in jobs):raise SystemExit('At least one job failed; no push performed')
    subprocess.run([sys.executable,'-u',str(HERE/'finish.py')],cwd=HERE.parents[1],env=env,check=True)


if __name__=='__main__':main()
