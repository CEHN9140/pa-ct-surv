"""Two-stage, dependency-aware GPU queues with explicit reused references."""
import argparse,subprocess,sys,time,traceback
from common import *
from stages import teacher_selection,student_registry,finish,complete_target_export


def execute(jobs,stage,env):
    pending=[j for j in jobs if not j['reused']];running={};codes={}
    while pending or running:
        while pending and len(running)<4:
            job=pending.pop(0);path=HERE/'jobs'/f'{job["name"]}.json';dump(path,job)
            with (HERE/'logs'/f'{job["name"]}.log').open('w') as out:
                p=subprocess.Popen([sys.executable,'-u',str(HERE/'worker.py'),'--job',str(path)],
                    cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            running[job['name']]=p
        dump(HERE/'status.json',dict(state='training',stage=stage,device='cuda',supervisor_pid=os.getpid(),
            running={name:p.pid for name,p in running.items()},pending=[j['name'] for j in pending],
            reused=[j['name'] for j in jobs if j['reused']],exit_codes=codes,
            updated=time.strftime('%Y-%m-%d %H:%M:%S%z')))
        time.sleep(5)
        for name,p in list(running.items()):
            if p.poll() is not None:codes[name]=p.returncode;del running[name]
    dump(HERE/f'{stage}_exit_codes.json',codes)
    if any(codes.values()):raise RuntimeError(f'{stage} has failed jobs: {codes}')


def supervise(resume_students=False):
    jobs=json.loads((HERE/'teacher_jobs.json').read_text())
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/pact55_mpl')
    if resume_students:
        selected=json.loads((HERE/'selected_teachers.json').read_text())['teachers']
        students=json.loads((HERE/'student_jobs.json').read_text())
        for teacher in selected:
            complete_target_export(teacher,HERE/'private/teacher_targets'/teacher['name'])
        for student in students:
            if not student['reused']:
                assert not Path(student['results']).exists(),'Inspect any partial training output before resuming'
    else:
        execute(jobs,'teachers',env)
        dump(HERE/'status.json',dict(state='selecting_teachers',device='cuda'))
        selected=teacher_selection(jobs)
        students=student_registry(selected);dump(HERE/'student_jobs.json',students)
    execute(students,'students',env)
    dump(HERE/'status.json',dict(state='verifying',device='cuda'))
    finish(jobs,students)
    dump(HERE/'status.json',dict(state='completed',device='cuda',
        teacher_configurations=24,student_configurations=30,
        new_training_fits=5*sum(not j['reused'] for j in jobs+students),
        updated=time.strftime('%Y-%m-%d %H:%M:%S%z')))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--supervise',action='store_true')
    ap.add_argument('--resume-students',action='store_true');a=ap.parse_args()
    if a.supervise:
        try:supervise(a.resume_students)
        except BaseException:
            traceback.print_exc()
            previous=json.loads((HERE/'status.json').read_text()) if (HERE/'status.json').exists() else {}
            dump(HERE/'status.json',dict(previous,state='failed',error=traceback.format_exc(),
                updated=time.strftime('%Y-%m-%d %H:%M:%S%z')))
            raise
        return
    if a.resume_students:
        previous=json.loads((HERE/'status.json').read_text())
        assert previous['state']=='failed' and previous['stage']=='students'
        dump(HERE/'student_startup_failure.json',previous)
        dump(HERE/'student_resume_config.json',dict(reason='Verified teacher target export lacked completion marker',
            no_teacher_retraining=True,teacher_targets_unchanged=True,
            selected_teachers_sha256=sha(HERE/'selected_teachers.json'),student_jobs_sha256=sha(HERE/'student_jobs.json'),
            source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
        for p in (HERE/'logs').glob('student_*.log'):
            p.rename(p.with_suffix('.startup_failure.log'))
        with (HERE/'logs/supervisor_resume_students.log').open('w') as out:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise','--resume-students'],
                cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        print('Resumed GPU student-search supervisor PID:',p.pid,flush=True);return
    assert json.loads((HERE/'smoke/verification.json').read_text())['complete']
    for folder in ['tests/52_pamt_topk_sweep','tests/53_eagle_patch_count_sweep','tests/54_gpu_pamt_temperature_sweep']:
        assert json.loads((ROOT/folder/'verification.json').read_text())['complete']
    assert json.loads((CORE/'GPU统一重训/verification.json').read_text())['complete']
    jobs=registry();references={}
    for job in jobs:
        if job['reused']:references[job['name']]=dict(job,hashes=validate_reference(job))
    dump(HERE/'references.json',references);dump(HERE/'teacher_jobs.json',jobs)
    dump(HERE/'experiment_config.json',dict(device='cuda',seed=123,teacher_patch_counts=PATCHES,
        teacher_pamt_topks=TOPKS,teacher_pamt_weights=PAMT,kd_weights=KD,kl_temperatures=TEMPERATURES,
        teacher_candidates=24,reused_teacher_candidates=7,new_teacher_fits=85,
        selected_teachers=2,student_candidates=30,max_new_student_fits=150,max_new_total_fits=235,
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        ranking='equal average ranks: Val C, AUC36, AUC60 high; positive Train-Val gap low',
        selection='Outer Val epoch/parameter selection; internal exploratory, not nested'))
    with (HERE/'launch.lock').open('x') as f:f.write('One staged search; inspect status before restart.\n')
    (HERE/'logs').mkdir(exist_ok=True)
    with (HERE/'logs/supervisor.log').open('w') as out:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--supervise'],
            cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    print('Joint GPU search supervisor PID:',p.pid,flush=True)


if __name__=='__main__':main()
