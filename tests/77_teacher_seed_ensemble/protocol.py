from pathlib import Path
import hashlib,json,sys
import numpy as np
from sklearn.model_selection import train_test_split
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURES=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
SEEDS=(123,42,7)
INNER_SPLIT_SEED=123

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)

def inputs():
    from dataset import load_radiomics_cohort,load_radiomics_features,radiomics_feature_groups
    c=load_radiomics_cohort(COHORT);x=load_radiomics_features(FEATURES,c)
    assert len(c)==721 and int(c.event.sum())==251 and x.shape==(721,413)
    assert c.case_id.is_unique and set(c.split)==set(range(5))
    return c,x,radiomics_feature_groups(list(x.columns),'class')

def partition(c,fold):
    train=np.flatnonzero(c.split.ne(fold));outer=np.flatnonzero(c.split.eq(fold))
    fit,stop=train_test_split(train,test_size=.2,stratify=c.iloc[train].event,random_state=INNER_SPLIT_SEED)
    fit,stop=np.asarray(fit),np.asarray(stop)
    assert not set(fit)&set(stop) and not set(train)&set(outer)
    assert set(fit)|set(stop)==set(train)
    return fit,stop,train,outer

def roles_info(c,fold):
    fit,stop,train,outer=partition(c,fold)
    return dict(fold=fold,split_seed=INNER_SPLIT_SEED,roles_sha256=hashlib.sha256(b''.join(v.astype(np.int64).tobytes() for v in (fit,stop,train,outer))).hexdigest(),
        counts={n:dict(patients=len(v),events=int(c.iloc[v].event.sum())) for n,v in [('fit',fit),('stop',stop),('outer_train',train),('outer_val',outer)]})

def config():
    import yaml
    old=yaml.safe_load((ROOT/'毕业论文/03_病理CT教师/结果/run_config.yaml').read_text())
    cfg=dict(device='cuda',lr=1e-4,weight_decay=5e-4,dropout=.25,num_epochs=30,patience=10,
        batch_size=32,cox_batch_size=32,survival_loss='cox',lambda_ct=0.,lambda_pa=0.,alignment_weight=.1)
    for key in ('device','lr','weight_decay','dropout','num_epochs','patience','batch_size','cox_batch_size','survival_loss','lambda_ct','lambda_pa'):
        assert cfg[key]==old[key],(key,cfg[key],old[key])
    cfg.update(seeds=SEEDS,inner_split_seed=INNER_SPLIT_SEED,inner_stop_fraction=.2,
        cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURES),
        model='Test65 Token Concat+Max Pool; EAGLE Top25 Virchow2, CT Radiomics413, MHA tau1, PAMT Top4 lambda0.1',
        selection='FIT/STOP within Outer Train; STOP first-best C-index; max30 patience10; refit full Outer Train from scratch fixed selected epochs',
        preprocessing='FIT-only scaler for inner selection; OuterTrain-only scaler for outer refit',
        initialization='all phases reset same specified seed; no downstream checkpoints loaded for initialization',
        ensemble='fixed members123/42/7; each model standardized using its full Outer Train eval risk mean/population std then equal average',
        interpretation='common observed errors vs training-randomness differences, not formal bias-variance-noise decomposition',
        historical_limitation='same cohort repeatedly explored; original global X-only radiomics filtering retained',
        source_sha256={p.name:sha(p) for p in HERE.glob('*.py')})
    assert cfg['cohort_sha256']==old['cohort_sha256'] and cfg['feature_sha256']==old['feature_sha256']
    return cfg
