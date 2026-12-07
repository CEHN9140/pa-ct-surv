from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import yaml
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURES=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
TEACHER=ROOT/'毕业论文/03_病理CT教师'
METHODS=('no_kd','mse','fitnet','rkd','probability_kl','listwise_kl')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)


def inputs():
    from dataset import load_radiomics_cohort,load_radiomics_features
    c=load_radiomics_cohort(COHORT);x=load_radiomics_features(FEATURES,c)
    assert len(c)==721 and c.event.sum()==251 and x.shape[1]==413
    return c,x


def config(method):
    return dict(method=method,device='cuda',seed=123,lr=1e-4,weight_decay=5e-4,dropout=.25,
        batch_size=32,max_epochs=30,patience=10,kd_weight=0. if method=='no_kd' else 10.,
        listwise_temperature=8.,probability_cuts_months=[24.,60.],rkd_angle_weight=2.,
        teacher=str(TEACHER),teacher_feature='fusion penultimate128 before final risk Linear',
        student='fresh DeepSurv413-128-64-1; feature64; FitNet-only training adapter64-128',
        selection='Outer Val C-index first maximum; same thesis protocol; not nested',
        teacher_targets='same-fold frozen multimodal teacher in-sample Train predictions; not OOF',
        no_unimodal_checkpoint_initialization=True,
        cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES))
