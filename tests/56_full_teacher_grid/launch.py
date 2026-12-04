"""Eight concurrent GPU configurations, each runs its five folds in order."""
import argparse,subprocess,time,traceback
from grid import *


def supervise():
    jobs=json.loads((HOME/'jobs.json').read_text());pending=[j for j in jobs if not j['reused']]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact56_mpl')
    running={};codes={}
    while pending or running:
        while pending and len(running)<8:
            job=pending.pop(0);path=HOME/'jobs'/f'{job["name"]}.json';dump(path,job)
            with (HOME/'logs'/f'{job["name"]}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HOME/'run.py'),'--job',str(path)],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            running[job['name']]=p
        dump(HOME/'status.json',dict(state='training',device='cuda',concurrency=8,supervisor_pid=os.getpid(),
            running={n:p.pid for n,p in running.items()},pending=[j['name'] for j in pending],
            reused_configurations=32,exit_codes=codes,updated=time.strftime('%Y-%m-%d %H:%M:%S%z')))
        time.sleep(5)
        for n,p in list(running.items()):
            if p.poll() is not None:codes[n]=p.returncode;del running[n]
    dump(HOME/'exit_codes.json',codes)
    if any(codes.values()):raise RuntimeError('Worker failure; inspect exit_codes.json and logs')
    dump(HOME/'status.json',dict(state='verifying',device='cuda'))
    finish_grid(jobs)
    dump(HOME/'status.json',dict(state='completed',device='cuda',unique_configurations=144,
        new_training_fits=560,updated=time.strftime('%Y-%m-%d %H:%M:%S%z')))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true');a=ap.parse_args()
    if a.supervise:
        try:supervise()
        except BaseException:
            traceback.print_exc();p=HOME/'status.json';old=json.loads(p.read_text()) if p.exists() else {}
            dump(p,dict(old,state='failed',error=traceback.format_exc()));raise
        return
    assert json.loads((HOME/'smoke/verification.json').read_text())['complete']
    assert json.loads((ROOT/'tests/55_joint_parameter_search/verification.json').read_text())['complete']
    jobs,aliases=candidates();references={}
    for job in jobs:
        if job['reused']:references[job['name']]=dict(job,hashes=validate_reference(job))
    aliases.to_csv(HOME/'grid_aliases.csv',index=False)
    dump(HOME/'jobs.json',jobs);dump(HOME/'references.json',references)
    dump(HOME/'experiment_config.json',dict(patches=PATCHES,topks=TOPKS,pamt_weights=WEIGHTS,
        device='cuda',concurrency=8,nominal_combinations=168,unique_configurations=144,
        reused_configurations=32,new_training_fits=560,seed=123,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in list(HOME.glob('*.py'))+
            [ROOT/'tests/55_joint_parameter_search/worker.py',ROOT/'tests/55_joint_parameter_search/common.py',
             ROOT/'tests/52_pamt_topk_sweep/run.py']}))
    with (HOME/'launch.lock').open('x') as f:f.write('One full grid; inspect status before restart.\n')
    (HOME/'logs').mkdir(exist_ok=True)
    with (HOME/'logs/supervisor.log').open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
            cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('Full teacher GPU grid supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
