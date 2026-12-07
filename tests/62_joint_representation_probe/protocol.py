from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import yaml
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURES=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));t.replace(p)


def inputs():
    from dataset import load_radiomics_cohort,load_radiomics_features,radiomics_feature_groups
    c=load_radiomics_cohort(COHORT);x=load_radiomics_features(FEATURES,c)
    assert len(c)==721 and c.event.sum()==251 and x.shape[1]==413
    return c,x,radiomics_feature_groups(list(x.columns),'class')


ALPHAS=(100.,10.,1.,.1,.01)
ARMS={'A':('raw','raw'),'B':('learned','raw'),'C':('raw','learned'),'D':('learned','learned')}

def config():
    return dict(device='cuda',seed=123,encoder='fresh joint Test58-B fused Cox only',
        lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,max_epochs=30,patience=10,
        raw_pa='mean of fixed EAGLE Top25 raw Virchow2 CLS1280',raw_ct='existing filtered Radiomics413',
        learned_pa_dim=256,learned_ct_dim=256,alphas=list(ALPHAS),readout='Breslow event-mean Cox + half block-specific L2',
        readout_solver='SciPy L-BFGS-B host control; analytic objective/gradient float64 CUDA',
        outer_protocol='original 5-fold; no outer validation encoder/penalty selection',
        inner_protocol='3-fold; each encoder selects budget using FIT/STOP inside inner Train then fresh refit',
        outer_encoder_budget='predefined median of three inner selected budgets, rounded to integer',
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')},cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES))
