"""Verify saved risks, then compare to the same GPU thesis baseline."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored
from run import *


def verify(folder):
    d=pd.read_csv(folder/'metrics.csv')
    d=d[d.fold.astype(str).isin([str(k) for k in range(5)])].copy()
    assert len(d)==5
    ids=[]
    for _,row in d.iterrows():
        for split in ['train','val']:
            p=pd.read_csv(folder/f'fold_{int(row.fold)}'/f'{split}_predictions.csv',dtype={'case_id':str})
            assert p.case_id.is_unique
            cc=concordance_index_censored(p['dfs.status'].astype(bool).to_numpy(),p['dfs.month'].to_numpy(),p.risk_score.to_numpy())[0]
            assert np.isclose(cc,row[f'{split}_cindex'],atol=1e-7)
            if split=='val':ids.extend(p.case_id)
    assert len(ids)==len(set(ids))==721
    return d


def main():
    baselines={'pamt':verify(TEACHER),'temperature':verify(STUDENT)}
    frames=[]
    for kind,base_value,values in [('pamt',10.,WEIGHTS),('temperature',8.,TEMPERATURES)]:
        base=baselines[kind]
        frames.append(base.assign(kind=kind,value=base_value,reference=True,delta_val_cindex=0.))
        for value in values:
            path=HERE/'results'/tag(kind,value)
            assert (path/'completed.json').exists()
            d=verify(path)
            ref=base.set_index('fold').loc[d.fold,'val_cindex'].to_numpy()
            d['delta_val_cindex']=d.val_cindex.to_numpy()-ref
            frames.append(d.assign(kind=kind,value=value,reference=False))
    d=pd.concat(frames,ignore_index=True)
    keys=['train_cindex','val_cindex','train_loss','val_loss','auc_36m','auc_60m','gap','delta_val_cindex']
    assert np.isfinite(d[keys].to_numpy()).all()
    d.to_csv(HERE/'fold_metrics.csv',index=False)
    out=d.groupby(['kind','value','reference'])[keys].agg(['mean','std'])
    out.columns=['_'.join(k) for k in out.columns]
    out.to_csv(HERE/'summary.csv')
    (HERE/'report.md').write_text('# GPU参数对照\n\n'+out.to_markdown()+
        '\n\n教师PAMT10、学生T8基准均来自本轮GPU重训；学生温度组固定同一个PAMT10教师。'
        '单种子、Outer Val选轮和参数探索，不是独立验证。未自动替换论文配置。\n')
    (HERE/'verification.json').write_text(json.dumps(dict(complete=True,new_configurations=10,
        new_training_folds=50,reference_configurations=2,patient_predictions_recomputed=True)))


if __name__=='__main__':main()
