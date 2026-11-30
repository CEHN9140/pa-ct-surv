import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    if (HERE/'warm_status.json').exists():raise FileExistsError('Warm diagnostic already launched')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    jobs=[(f,subprocess.Popen([sys.executable,'-u',str(HERE/'warm_diagnostic.py'),'--fold',str(f)],cwd=ROOT,env=env)) for f in range(5)]
    while True:
        (HERE/'warm_status.json').write_text(json.dumps([dict(fold=f,pid=p.pid,exit_code=p.poll(),status='running' if p.poll() is None else ('complete' if p.returncode==0 else 'failed')) for f,p in jobs],indent=2))
        if all(p.poll() is not None for _,p in jobs):break
        time.sleep(5)
    if any(p.returncode for _,p in jobs):raise SystemExit('Warm diagnostic failed; main finisher will withhold publication')


if __name__=='__main__':main()
