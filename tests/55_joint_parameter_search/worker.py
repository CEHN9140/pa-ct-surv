"""One five-fold job; only teacher geometry or student KD settings vary."""
import argparse,importlib.util,json,sys,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from common import *
sys.path.insert(0,str(ROOT))


def load_variable_module():
    p=ROOT/'tests/52_pamt_topk_sweep/run.py'
    spec=importlib.util.spec_from_file_location('test55_variable_teacher',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def fit_teacher(job,smoke=False):
    import torch
    import ct_radiomics_train as training
    from dataset import load_radiomics_cohort,load_radiomics_features,radiomics_feature_groups
    mod=load_variable_module()
    c=load_radiomics_cohort(COHORT);x=load_radiomics_features(FEATURES,c)
    count=job['patches']
    if count!=25:
        source=Path('/home/gly001/cqj/data/lung_cancer/pathology/virchow/virchow2')
        selections=Path('/home/gly001/cqj/EAGLE/output/pa_ct_surv/eagle_stamp_top25_virchow2/selections')
        c['pa_path']=[str(source/f'{p}.h5') for p in c.pa_id]
        c['selection_path']=[str(selections/p/'selection.h5') for p in c.pa_id]
    args=SimpleNamespace(num_epochs=1 if smoke else 30,patience=10,lr=1e-4,weight_decay=5e-4,
        batch_size=32,cox_batch_size=32,dropout=.25,seed=123,survival_loss='cox',lambda_ct=0.,lambda_pa=0.,
        fusion_type='crossattention',radiomics_grouping='class',pa_l2_normalize=False,pa_model='abmil',
        alignment_weight=job['pamt'],alignment_topk=job['topk'])
    config=dict(vars(args),model='radiomics_teacher',device='cuda',patch_count=count,
        results_root=job['results'],checkpoint_root=job['checkpoints'],cohort_csv=str(COHORT),
        feature_file=str(FEATURES),cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES),
        feature_names=list(x.columns),radiomics_groups=radiomics_feature_groups(list(x.columns),'class'),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'ct_radiomics_train.py',
            ROOT/'pact_train.py',ROOT/'model/radiomics.py',ROOT/'tests/52_pamt_topk_sweep/run.py',ROOT/'loss/pamt_alignment.py']},
        initialization='new jointly trained teacher; fixed public Virchow2 features; no unimodal warmstart',
        selection='Outer Val C-index, exploratory, not nested',alignment='dot/temperature1/original TopK sum',
        insufficient_patches='use all available; Top100 has one short bag; no patient exclusion')
    original_loader=training.build_dataloader;original_splits=training.cv_splits
    def loader(*pos,**kw):kw['batch_size']=1;return original_loader(*pos,**kw)
    def splits(cohort):
        pairs=list(original_splits(cohort));return pairs[:1] if smoke else pairs
    with patch.object(training,'RadiomicsPaDataset',lambda s,f,t:mod.VariableDataset(s,f,t,count)), \
         patch.object(training,'RadiomicsTeacher',mod.VariableTeacher), \
         patch.object(training,'build_dataloader',loader),patch.object(training,'cv_splits',splits):
        training.fit_folds(c,x,job['results'],job['checkpoints'],args,torch.device('cuda'),run_config=config)


def student_command(job):
    return ['ct_radiomics_train.py','--device','cuda','--cohort_csv',str(COHORT),'--feature_file',str(FEATURES),
        '--num_epochs','30','--patience','10','--lr','1e-4','--weight_decay','5e-4','--dropout','.25',
        '--seed','123','--batch_size','32','--teacher_results',job['teacher_targets'],
        '--alpha_kd',str(job['kd']),'--distill_mode','listwise_kd','--kd_temperature',str(job['temperature']),
        '--results_root',job['results'],'--checkpoint_root',job['checkpoints']]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    job=json.loads(a.job.read_text())
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback forbidden')
    torch.set_num_threads(1)
    print(job['name'],'GPU:',torch.cuda.get_device_name(0),flush=True)
    if a.smoke:
        if job['kind']!='teacher':raise ValueError('Smoke is a real teacher fit')
        job=dict(job,results=str(HERE/'smoke'/job['name']/'results'),checkpoints=str(HERE/'smoke'/job['name']/'checkpoints'))
    if job['kind']=='teacher':fit_teacher(job,smoke=a.smoke)
    elif job['kind']=='student':
        import ct_radiomics_train as training
        sys.argv=student_command(job);training.main(teacher=False)
    else:raise ValueError(job['kind'])
    dump(Path(job['results'])/'completed.json',dict(configuration=job['name'],folds=1 if a.smoke else 5,
        device='cuda',smoke=a.smoke,finished_at=time.strftime('%Y-%m-%d %H:%M:%S%z')))


if __name__=='__main__':main()
