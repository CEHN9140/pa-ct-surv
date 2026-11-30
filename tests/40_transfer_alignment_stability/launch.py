import json
import os
from pathlib import Path
import subprocess
import sys
import argparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    state=HERE/'status.json'
    args=argparse.ArgumentParser();args.add_argument('--resume',action='store_true');args=args.parse_args()
    if state.exists() and not (args.resume and json.loads(state.read_text())['status']=='failed'):
        raise FileExistsError('Already launched; --resume only permits a failed run')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0')
    state.write_text(json.dumps(dict(status='running',pid=os.getpid())))
    try:
        for script in ['analysis.py','finish.py']:
            subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,env=env,check=True)
        state.write_text(json.dumps(dict(status='complete',pushed=True)))
    except Exception as exc:
        state.write_text(json.dumps(dict(status='failed',error=str(exc))));raise


if __name__=='__main__':main()
