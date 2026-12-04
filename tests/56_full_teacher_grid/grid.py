"""Full finite teacher grid; reuse every matching completed GPU run."""
import sys
from pathlib import Path
HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
sys.path.insert(0,str(ROOT/'tests/55_joint_parameter_search'))
import common
from common import *
common.HERE=HOME
PATCHES=[10,25,50,100]
TOPKS=list(range(1,8))
WEIGHTS=[0.,.1,1.,5.,10.,20.]


def identity(p,k,w):return (p,2 if w==0 else k,float(w))


def candidates():
    prior=json.loads((ROOT/'tests/55_joint_parameter_search/teacher_jobs.json').read_text())
    lookup={identity(j['patches'],j['topk'],j['pamt']):j for j in prior}
    for _,r in existing().query("kind == 'teacher'").iterrows():
        key=identity(int(r.patches),int(r.topk),float(r.pamt))
        if key in lookup:continue
        result=Path(r.path);cfg=yaml.safe_load((result/'run_config.yaml').read_text())
        ckpt=cfg.get('checkpoint_root',result.parent.parent/'checkpoints'/result.name)
        lookup[key]=dict(results=str(result),checkpoints=str(ckpt))
    jobs=[];aliases=[];seen=set()
    for p,k,w in itertools.product(PATCHES,TOPKS,WEIGHTS):
        key=identity(p,k,w);name=f'full_p{key[0]}_k{key[1]}_w{key[2]:g}'
        aliases.append(dict(patches=p,requested_topk=k,pamt=w,configuration=name,
                            note='TopK inactive when alignment weight=0' if w==0 else ''))
        if key in seen:continue
        seen.add(key);old=lookup.get(key)
        jobs.append(dict(name=name,kind='teacher',patches=p,topk=key[1],pamt=w,reused=bool(old),
            results=old['results'] if old else str(HOME/'results'/name),
            checkpoints=old['checkpoints'] if old else str(HOME/'checkpoints'/name)))
    assert len(aliases)==168 and len(jobs)==144
    assert sum(j['reused'] for j in jobs)==32
    return jobs,pd.DataFrame(aliases)


def finish_grid(jobs):
    ranked,folds=rank_jobs(jobs,verify=True)
    ranked.to_csv(HOME/'teacher_rankings.csv',index=False)
    folds.to_csv(HOME/'fold_metrics.csv',index=False)
    best=next(j for j in jobs if j['name']==ranked.iloc[0]['name'])
    dump(HOME/'selected_teacher.json',dict(scope='Best observed in the declared full finite GPU teacher grid',
        configuration=best,metrics=ranked.iloc[0][['train_cindex','val_cindex','auc_36m','auc_60m','positive_gap','score']].to_dict(),
        limitations='Outer Val selects epochs and parameters; exploratory internal results, not global or independent validation'))
    cols=['name','patches','topk','pamt','train_cindex','val_cindex','auc_36m','auc_60m','positive_gap','score','pareto']
    (HOME/'report.md').write_text('# GPU教师全网格结果\n\n'+ranked[cols].to_markdown(index=False,floatfmt='.5f')+
        '\n\n168个名义组合；权重0的TopK等价项合并，144组有效配置。四项平均秩与test55相同，训练C通过正向Train−Val差距进入。完整复算五折患者覆盖、标签、C-index和36/60月AUC。仅为所列范围内的探索性最优，没有自动替换论文或学生教师。\n')
    dump(HOME/'verification.json',dict(complete=True,nominal_combinations=168,unique_configurations=144,
        reused_gpu_configurations=32,new_configurations=112,new_training_fits=560,
        all_predictions_cindex_auc_recomputed=True,patients_per_oof=721))
