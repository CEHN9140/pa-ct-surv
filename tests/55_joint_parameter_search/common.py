"""Finite candidate registry and prediction audits for the joint search."""
import hashlib,itertools,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
from analyze import HERE,ROOT,CORE,score,existing

COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURES=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
PATCHES=[10,25,50,100]
TOPKS=[2,6]
PAMT=[.1,5.,10.]
KD=[.3,1.,5.,10.,20.]
TEMPERATURES=[2.,4.,8.]
BASE_TEACHER=CORE/'03_病理CT教师/结果'
BASE_STUDENT=CORE/'04_CT学生_KL/结果'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));os.replace(temp,path)


def teacher_id(p,k,w):return f'teacher_p{p}_k{k}_w{w:g}'


def registry():
    old=existing().query("kind == 'teacher'")
    lookup={(int(r.patches),int(r.topk),float(r.pamt)):r.path for _,r in old.iterrows()}
    jobs=[]
    for p,k,w in itertools.product(PATCHES,TOPKS,PAMT):
        name=teacher_id(p,k,w);source=lookup.get((p,k,w))
        result=Path(source) if source else HERE/'results'/name
        config=yaml.safe_load((result/'run_config.yaml').read_text()) if source else {}
        ckpt=Path(config.get('checkpoint_root',result.parent.parent/'checkpoints'/result.name)) if source else HERE/'checkpoints'/name
        jobs.append(dict(name=name,kind='teacher',patches=p,topk=k,pamt=w,reused=bool(source),
                         results=str(result),checkpoints=str(ckpt)))
    assert len(jobs)==24 and sum(j['reused'] for j in jobs)==7
    return jobs


def metrics(folder,verify=False,pa_ids=False):
    folder=Path(folder)
    d=pd.read_csv(folder/'metrics.csv')
    d=d[d.fold.astype(str).isin([str(k) for k in range(5)])].copy()
    assert len(d)==5 and set(d.fold.astype(str))==set(map(str,range(5)))
    keys=['train_cindex','val_cindex','auc_36m','auc_60m']
    assert np.isfinite(d[keys].to_numpy()).all()
    if verify:
        cohort=pd.read_csv(COHORT,dtype={'ct_id':str,'pa_id':str}).set_index('ct_id');all_ids=[]
        for _,row in d.iterrows():
            fold=int(row.fold);frames={}
            for split in ['train','val']:
                p=pd.read_csv(folder/f'fold_{fold}'/f'{split}_predictions.csv',dtype={'case_id':str})
                if pa_ids:
                    mapping=pd.Series(cohort.index.to_numpy(),index=cohort.pa_id)
                    p['case_id']=p.case_id.map(mapping)
                    assert p.case_id.notna().all()
                expected=cohort[cohort.split.eq(fold) if split=='val' else cohort.split.ne(fold)]
                assert p.case_id.is_unique and set(p.case_id)==set(expected.index)
                ref=expected.loc[p.case_id]
                assert np.array_equal(p['dfs.status'],ref.event) and np.allclose(p['dfs.month'],ref.time)
                assert np.isfinite(p.risk_score).all()
                cc=concordance_index_censored(p['dfs.status'].astype(bool).to_numpy(),p['dfs.month'].to_numpy(),p.risk_score.to_numpy())[0]
                assert np.isclose(cc,row[f'{split}_cindex'],atol=1e-7,rtol=0)
                frames[split]=p
                if split=='val':all_ids.extend(p.case_id)
            a,b=frames['train'],frames['val']
            yt=Surv.from_arrays(a['dfs.status'].astype(bool),a['dfs.month'])
            yv=Surv.from_arrays(b['dfs.status'].astype(bool),b['dfs.month'])
            for month in [36,60]:
                auc=float(cumulative_dynamic_auc(yt,yv,b.risk_score,[month])[0][0])
                assert np.isclose(auc,row[f'auc_{month}m'],atol=1e-7,rtol=0)
        assert len(all_ids)==len(set(all_ids))==721
    return d


def validate_reference(job):
    result=Path(job['results']);cfg=yaml.safe_load((result/'run_config.yaml').read_text())
    assert cfg['device']=='cuda' and cfg['seed']==123
    assert cfg['lr']==1e-4 and cfg['weight_decay']==5e-4 and cfg['dropout']==.25
    assert cfg['cohort_sha256']==sha(COHORT) and cfg['feature_sha256']==sha(FEATURES)
    assert cfg['alignment_topk']==job['topk'] and cfg['alignment_weight']==job['pamt']
    assert cfg.get('patch_count',cfg.get('pa_patches',25))==job['patches']
    metrics(result,verify=True)
    for fold in range(5):assert (Path(job['checkpoints'])/f'fold_{fold}'/'best_model.pth').is_file()
    return dict(config_sha256=sha(result/'run_config.yaml'),metrics_sha256=sha(result/'metrics.csv'))


def pareto(frame):
    d=frame.copy()
    values=np.column_stack([d.val_cindex,d.auc_36m,d.auc_60m,-d.positive_gap])
    d['pareto']= [not any(np.all(other>=v) and np.any(other>v) for other in values) for v in values]
    return d


def rank_jobs(jobs,verify=False):
    rows=[];folds=[]
    for job in jobs:
        d=metrics(job['results'],verify=verify)
        fields=['train_cindex','val_cindex','auc_36m','auc_60m']
        rows.append(dict(job,**d[fields].mean().to_dict(),
                         **{key+'_std':float(d[key].std(ddof=1)) for key in fields}))
        folds.append(d.assign(configuration=job['name']))
    ranked=score(pd.DataFrame(rows))
    ranked=ranked.sort_values(['score','val_cindex','auc_36m','auc_60m','name'],ascending=[True,False,False,False,True])
    return pareto(ranked),pd.concat(folds,ignore_index=True)
