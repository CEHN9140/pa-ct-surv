"""Deterministic stage selection and provenance-isolated teacher target exports."""
import shutil
from common import *


def teacher_selection(jobs):
    references=json.loads((HERE/'references.json').read_text())
    for job in jobs:
        if job['reused']:
            prior=references[job['name']]['hashes']
            assert sha(Path(job['results'])/'run_config.yaml')==prior['config_sha256']
            assert sha(Path(job['results'])/'metrics.csv')==prior['metrics_sha256']
    ranked,folds=rank_jobs(jobs,verify=True)
    ranked.to_csv(HERE/'teacher_rankings.csv',index=False)
    folds.to_csv(HERE/'teacher_fold_metrics.csv',index=False)
    lookup={j['name']:j for j in jobs}
    selected=[lookup[name] for name in ranked.name.head(2)]
    dump(HERE/'selected_teachers.json',dict(selection='equal four-component mean rank; lowest wins',
        scope='24 candidates; Outer Val reused for epoch/parameter selection',teachers=selected))
    return selected


def complete_target_export(job,target):
    """Publish the readiness marker only after all five unchanged risks pass audit."""
    source=Path(job['results']);target=Path(target)
    metrics(source,verify=True)
    cfg=yaml.safe_load((target/'run_config.yaml').read_text())
    provenance=json.loads((target/'provenance.json').read_text())
    assert cfg['device']=='cuda' and cfg['model']=='radiomics_teacher'
    assert cfg['cohort_sha256']==sha(COHORT) and cfg['feature_sha256']==sha(FEATURES)
    assert provenance['teacher_configuration']==job
    assert cfg['original_config_sha256']==sha(source/'run_config.yaml')
    for fold in range(5):
        p=source/f'fold_{fold}/train_predictions.csv';q=target/f'fold_{fold}/train_predictions.csv'
        assert sha(p)==sha(q)==provenance['train_risk_hashes'][str(fold)]
    dump(target/'completed.json',dict(folds=5,patients=721,teacher=job['name'],
        source_predictions_verified=True,target_copy_hashes_verified=True,no_risk_transform=True))


def export_targets(job):
    source=Path(job['results']);target=HERE/'private/teacher_targets'/job['name']
    source_cfg=yaml.safe_load((source/'run_config.yaml').read_text())
    assert source_cfg['device']=='cuda'
    cfg=dict(source_cfg,model='radiomics_teacher',cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES),
             target_export='unchanged same-fold training risks only; not a teacher model checkpoint',
             original_source=str(source),original_config_sha256=sha(source/'run_config.yaml'))
    target.mkdir(parents=True,exist_ok=False)
    (target/'run_config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True))
    hashes={}
    for fold in range(5):
        p=source/f'fold_{fold}/train_predictions.csv';q=target/f'fold_{fold}/train_predictions.csv'
        q.parent.mkdir();shutil.copyfile(p,q)
        assert sha(p)==sha(q);hashes[str(fold)]=sha(p)
    dump(target/'provenance.json',dict(teacher_configuration=job,train_risk_hashes=hashes,
        no_weights_copied=True,no_risk_transform=True))
    complete_target_export(job,target)
    return target


def student_registry(selected):
    jobs=[]
    for teacher in selected:
        target=export_targets(teacher)
        default=(teacher['patches'],teacher['topk'],teacher['pamt'])==(25,2,10.)
        for kd,temp in itertools.product(KD,TEMPERATURES):
            name=f'student_{teacher["name"]}_a{kd:g}_t{temp:g}'
            old=None
            if default and kd==10.:
                old=BASE_STUDENT if temp==8. else ROOT/f'tests/54_gpu_pamt_temperature_sweep/results/temperature_{temp:g}'
            result=old if old else HERE/'results'/name
            if old:
                cfg=yaml.safe_load((old/'run_config.yaml').read_text())
                assert cfg['device']=='cuda' and cfg['alpha_kd']==kd and cfg['kd_temperature']==temp
                assert Path(cfg['teacher_results'])==BASE_TEACHER
                checkpoint=cfg['checkpoint_root']
            else:checkpoint=str(HERE/'checkpoints'/name)
            jobs.append(dict(name=name,kind='student',teacher=teacher['name'],patches=teacher['patches'],
                topk=teacher['topk'],pamt=teacher['pamt'],kd=kd,temperature=temp,reused=bool(old),
                teacher_targets=str(target),results=str(result),checkpoints=checkpoint))
    assert len(jobs)==30
    return jobs


def finish(teachers,students):
    teacher_ranks,teacher_folds=rank_jobs(teachers,verify=True)
    ranked,folds=rank_jobs(students,verify=True)
    ranked.to_csv(HERE/'student_rankings.csv',index=False)
    folds.to_csv(HERE/'student_fold_metrics.csv',index=False)
    best_teacher=next(j for j in teachers if j['name']==teacher_ranks.iloc[0]['name'])
    best_student=next(j for j in students if j['name']==ranked.iloc[0]['name'])
    source_teacher=next(j for j in teachers if j['name']==best_student['teacher'])
    baseline=[]
    for label,path in [('pathology',CORE/'01_单模态病理/结果'),('ct',CORE/'02_单模态CT/结果'),
                       ('teacher',BASE_TEACHER),('student',BASE_STUDENT)]:
        d=metrics(path,verify=True,pa_ids=label=='pathology')
        baseline.append(dict(model=label,**d[['train_cindex','val_cindex','auc_36m','auc_60m']].mean().to_dict()))
    pd.DataFrame(baseline).to_csv(HERE/'gpu_baselines.csv',index=False)
    dump(HERE/'selected_parameters.json',dict(
        scope='Best observed under approved staged candidate grid; not global/unbiased validation',
        scoring='Four equal mean ranks; train enters as positive Train-Val gap',
        best_teacher=best_teacher,best_student=best_student,teacher_for_best_student=source_teacher,
        joint_parameters=dict(eagle_patches=best_student['patches'],pamt_topk=best_student['topk'],
            pamt_weight=best_student['pamt'],kd_weight=best_student['kd'],kl_temperature=best_student['temperature']),
        teacher_metrics=teacher_ranks.iloc[0][['train_cindex','val_cindex','auc_36m','auc_60m','positive_gap','score']].to_dict(),
        student_metrics=ranked.iloc[0][['train_cindex','val_cindex','auc_36m','auc_60m','positive_gap','score']].to_dict()))
    fields=['name','patches','topk','pamt','train_cindex','val_cindex','auc_36m','auc_60m','positive_gap','score','pareto']
    (HERE/'report.md').write_text('# 五参数分阶段联合搜索结果\n\n'+
        '四项等权平均秩，越小越好；Train以正向Train−Val差距进入，非单独最大化。Outer Val反复用于选轮和参数选择，属于探索性结果。\n\n教师24组\n\n'+
        teacher_ranks[fields].to_markdown(index=False,floatfmt='.5f')+
        '\n\n学生30组（来自入围两个教师）\n\n'+ranked[fields[:4]+['kd','temperature']+fields[4:]].to_markdown(index=False,floatfmt='.5f')+
        '\n\n本轮默认GPU基准\n\n'+pd.DataFrame(baseline).to_markdown(index=False,floatfmt='.5f')+
        '\n\n最终五参数组合与实际权重路径见selected_parameters.json。未自动替换论文结果。不是所有教师各自全部蒸馏配置的全穷举，不能保证全局最优。\n')
    dump(HERE/'verification.json',dict(complete=True,teacher_configurations=24,student_configurations=30,
        patient_count=721,events=251,predictions_cindex_auc_recomputed=True,
        new_teacher_fits=5*sum(not j['reused'] for j in teachers),
        new_student_fits=5*sum(not j['reused'] for j in students),thesis_unchanged=True))
