"""No-training early/late pair transitions and fixed-weight modality fusion."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from common import HERE,PA,CT,pairs,calibrate
from sksurv.metrics import concordance_index_censored


def transition(a,b,time,event):
    first=pairs(a,time,event);last=pairs(b,time,event)
    assert np.array_equal(first[['i','j']],last[['i','j']])
    rows=[]
    for kind in ['all','EE','EC','EE_gap24']:
        mask=np.ones(len(first),dtype=bool) if kind=='all' else ((first.type=='EE')&(first.gap>24) if kind=='EE_gap24' else first.type==kind)
        x=first.loc[mask,'credit'].to_numpy();y=last.loc[mask,'credit'].to_numpy()
        rows.append(dict(pair_type=kind,n_pairs=len(x),early_c=float(x.mean()) if len(x) else np.nan,late_c=float(y.mean()) if len(y) else np.nan,
            corrected=int(((x==0)&(y==1)).sum()),destroyed=int(((x==1)&(y==0)).sum()),net_credit=float((y-x).sum()),
            early_ties=int((x==.5).sum()),late_ties=int((y==.5).sum())))
    return rows


def main():
    out=HERE/'results/pair_audit';out.mkdir(parents=True,exist_ok=False)
    trajectory=ROOT/'tests/35_pathology_early_steps/results';meta=pd.read_csv(trajectory/'trajectory.csv')
    transitions=[]
    for fold in range(5):
        for split in ['train','val']:
            part=meta[(meta.fold==fold)&(meta.split==split)]
            for ea,eb in [(0,1),(1,5),(5,10),(10,30)]:
                sa=int(part[part.epoch==ea].step.max());sb=int(part[part.epoch==eb].step.max())
                a=pd.read_csv(trajectory/f'fold_{fold}/step_{sa:04d}/{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id')
                b=pd.read_csv(trajectory/f'fold_{fold}/step_{sb:04d}/{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id').loc[a.index]
                assert np.array_equal(a[['dfs.month','dfs.status']],b[['dfs.month','dfs.status']])
                transitions.extend(dict(fold=fold,split=split,early_epoch=ea,late_epoch=eb,**row) for row in transition(a.risk_score,b.risk_score,a['dfs.month'],a['dfs.status']))
    pd.DataFrame(transitions).to_csv(out/'early_late_pair_transitions.csv',index=False)
    table=pd.read_csv(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv',dtype={'pa_id':str,'ct_id':str})
    mapping=table.set_index('pa_id').ct_id
    overlap=[];fusion=[]
    pa_base=ROOT/'results/pact_v8/pathology'/PA;ct_base=ROOT/'results/pact_v8/ct_radiomics'/CT
    for fold in range(5):
        frames={}
        for split in ['train','val']:
            a=pd.read_csv(pa_base/f'fold_{fold}/{split}_predictions.csv',dtype={'case_id':str})
            a.case_id=a.case_id.map(mapping);a=a.set_index('case_id')
            b=pd.read_csv(ct_base/f'fold_{fold}/{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id').loc[a.index]
            assert np.array_equal(a[['dfs.month','dfs.status']],b[['dfs.month','dfs.status']])
            frames[split]=(a,b)
        ta,tb=frames['train'];a,b=frames['val']
        za,_,_=calibrate(a.risk_score,ta.risk_score);zb,_,_=calibrate(b.risk_score,tb.risk_score)
        risk=(za+zb)/2
        p=pairs(a.risk_score,a['dfs.month'],a['dfs.status']);c=pairs(b.risk_score,b['dfs.month'],b['dfs.status']);f=pairs(risk,a['dfs.month'],a['dfs.status'])
        for kind in ['all','EE','EC','EE_gap24']:
            mask=np.ones(len(p),dtype=bool) if kind=='all' else ((p.type=='EE')&(p.gap>24) if kind=='EE_gap24' else p.type==kind)
            x=p.loc[mask,'credit'].to_numpy();y=c.loc[mask,'credit'].to_numpy();z=f.loc[mask,'credit'].to_numpy()
            overlap.append(dict(fold=fold,pair_type=kind,n_pairs=len(x),pa_c=x.mean(),ct_c=y.mean(),fixed_fusion_c=z.mean(),
                both_correct=int(((x==1)&(y==1)).sum()),both_wrong=int(((x==0)&(y==0)).sum()),ct_correct_pa_wrong=int(((x==0)&(y==1)).sum()),pa_correct_ct_wrong=int(((x==1)&(y==0)).sum()),
                oracle_union_credit=float(np.maximum(x,y).mean()),pa_ties=int((x==.5).sum()),ct_ties=int((y==.5).sum())))
        folder=out/f'fold_{fold}';folder.mkdir()
        pd.DataFrame({'case_id':a.index,'dfs.status':a['dfs.status'],'dfs.month':a['dfs.month'],'risk_score':risk}).to_csv(folder/'fusion_predictions.csv',index=False)
        fusion.append(dict(fold=fold,pa_cindex=concordance_index_censored(a['dfs.status'].astype(bool),a['dfs.month'],a.risk_score)[0],ct_cindex=concordance_index_censored(b['dfs.status'].astype(bool),b['dfs.month'],b.risk_score)[0],fusion_cindex=concordance_index_censored(a['dfs.status'].astype(bool),a['dfs.month'],risk)[0]))
    pd.DataFrame(overlap).to_csv(out/'modality_pair_overlap.csv',index=False)
    pd.DataFrame(fusion).to_csv(out/'fixed_fusion_metrics.csv',index=False)
    (out/'completed.json').write_text(json.dumps(dict(folds=5,early_late_comparisons=4,fusion='predefined equal z-risk, no fitted coefficient')))


if __name__=='__main__':main()
