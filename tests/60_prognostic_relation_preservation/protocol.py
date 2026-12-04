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


def config(arm):
    return dict(arm=arm,device='cuda',seed=123,lr=1e-4,weight_decay=5e-4,dropout=.25,
        num_epochs=30,patience=10,batch_size=32,cox_batch_size=32,survival_loss='cox',
        auxiliary_weight=0. if arm=='A' else 1.,margin_cap=1.,
        selection='Outer Val C-index first maximum, not nested; no Outer Val labels in reference generation',
        reference_protocol='3-fold outer-train crossfit; internal80/20 FIT/STOP selection then refit',
        auxiliary_pairs='same inner held fold only; identical eligibility for B/C/D',
        initialization='new joint teacher; no project unimodal checkpoint',
        cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES),
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')})
