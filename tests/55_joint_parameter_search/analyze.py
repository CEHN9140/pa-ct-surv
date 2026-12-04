"""Audit existing GPU runs, then rank with a declared four-component objective."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CORE=ROOT/'毕业论文'


def score(frame):
    d=frame.copy()
    d['positive_gap']=(d.train_cindex-d.val_cindex).clip(lower=0)
    for key,ascending in [('val_cindex',False),('auc_36m',False),('auc_60m',False),('positive_gap',True)]:
        d[key+'_rank']=d[key].rank(ascending=ascending,method='average')
    d['score']=d[[x+'_rank' for x in ['val_cindex','auc_36m','auc_60m','positive_gap']]].mean(axis=1)
    return d.sort_values(['score','val_cindex','auc_36m','auc_60m'],ascending=[True,False,False,False])


def read(folder):
    d=pd.read_csv(folder/'metrics.csv')
    d=d[d.fold.astype(str).isin([str(i) for i in range(5)])]
    assert len(d)==5
    keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert np.isfinite(d[keys].to_numpy()).all()
    return d[keys].mean().to_dict()


def existing():
    rows=[]
    def add(kind,folder,patches=25,topk=2,pamt=10.,kd=10.,temperature=8.):
        rows.append(dict(kind=kind,path=str(folder),patches=patches,topk=topk,pamt=pamt,
                         kd=kd,temperature=temperature,**read(folder)))
    add('teacher',CORE/'03_病理CT教师/结果')
    for k in [1,3,4,5,6,7]:add('teacher',ROOT/f'tests/52_pamt_topk_sweep/results/topk_{k}',topk=k)
    for p in [10,50,100]:add('teacher',ROOT/f'tests/53_eagle_patch_count_sweep/results/patches_{p}',patches=p)
    for w in [0,.1,1,5,20]:add('teacher',ROOT/f'tests/54_gpu_pamt_temperature_sweep/results/pamt_{w:g}',pamt=w)
    add('student',CORE/'04_CT学生_KL/结果')
    for t in [.5,1,2,4,16]:add('student',ROOT/f'tests/54_gpu_pamt_temperature_sweep/results/temperature_{t:g}',temperature=t)
    return pd.DataFrame(rows)


def main():
    d=existing();d.to_csv(HERE/'existing_runs.csv',index=False)
    teacher=d[d.kind.eq('teacher')]
    axes={
        'eagle_patch_count':teacher[(teacher.topk==2)&(teacher.pamt==10)],
        'pamt_topk':teacher[(teacher.patches==25)&(teacher.pamt==10)],
        'pamt_weight':teacher[(teacher.patches==25)&(teacher.topk==2)],
        'temperature':d[d.kind.eq('student')],
        'all_existing_teachers':teacher,
    }
    parts=[]
    for axis,frame in axes.items():parts.append(score(frame).assign(axis=axis))
    out=pd.concat(parts,ignore_index=True);out.to_csv(HERE/'existing_rankings.csv',index=False)
    report='# 已完成GPU实验的综合排序\n\n'
    report+='评分预先明确为四项等权平均秩：Val C-index、36月AUC、60月AUC越高越好，max(Train−Val C-index,0)越小越好。分数越小越好；同分优先Val C-index。训练C-index不单独最大化，以免奖励过拟合。该评分是透明的研究选择，不是唯一客观最优标准。\n\n'
    for axis in axes:
        view=out[out.axis.eq(axis)]
        report+='\n'+axis+'\n\n'+view[['patches','topk','pamt','kd','temperature','train_cindex','val_cindex','auc_36m','auc_60m','positive_gap','score']].to_markdown(index=False,floatfmt='.5f')+'\n'
    report+='\n单项最优不代表组合已被训练验证。当前没有同一GPU教师条件下的KD权重网格，因此暂不能宣称五参数联合最优。排名来自反复使用的同一内部五折，搜索本身会产生选择偏差，不能将搜索后最大值当作无偏泛化估计。\n'
    (HERE/'existing_report.md').write_text(report)
    print(out.groupby('axis',sort=False).head(1)[['axis','patches','topk','pamt','temperature','score']].to_string(index=False))


if __name__=='__main__':main()
