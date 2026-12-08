from pathlib import Path
import hashlib, json, sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
COHORT = ROOT / 'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURES = Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
SETTINGS = {'E':(4,.1),'F':(4,.1)}
BETAS={'A':0.,'D':1.,'E':10.,'F':30.}
ARMS = tuple(SETTINGS)
REFERENCES = {'A': ('65_token_concat_max_pamt','k4_w0.1'), 'D': ('74_survrnc_representation','D')}


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def inputs():
    from dataset import load_radiomics_cohort, load_radiomics_features, radiomics_feature_groups
    c = load_radiomics_cohort(COHORT); x = load_radiomics_features(FEATURES, c)
    assert len(c) == 721 and c.event.sum() == 251 and x.shape == (721, 413)
    assert set(c.split) == set(range(5)) and not c.case_id.duplicated().any()
    return c, x, radiomics_feature_groups(list(x.columns), 'class')


def config(arm=None):
    import yaml
    core_files=('models.py','survrnc.py','trainer.py','train.py')
    for name in core_files:
        assert (HERE/name).read_bytes()==(ROOT/'tests/74_survrnc_representation'/name).read_bytes(), name
    source = ROOT / '毕业论文/03_病理CT教师/结果/run_config.yaml'
    old = yaml.safe_load(source.read_text())
    cfg = dict(device='cuda', seed=123, lr=1e-4, weight_decay=5e-4, dropout=.25,
               num_epochs=30, patience=10, batch_size=32, cox_batch_size=32,
               survival_loss='cox', lambda_ct=0., lambda_pa=0., alignment_weight=0.)
    for key in ('device','seed','lr','weight_decay','dropout','num_epochs','patience',
                'batch_size','cox_batch_size','lambda_ct','lambda_pa','survival_loss'):
        assert old[key] == cfg[key], (key, old[key], cfg[key])
    for key, path in [('cohort_sha256', COHORT), ('feature_sha256', FEATURES)]:
        cfg[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert cfg[key] == old[key]
    assert old['pa_model'] == 'abmil' and not old['pa_l2_normalize']
    if arm is not None:
        cfg.update(alignment_topk=SETTINGS[arm][0],alignment_weight=SETTINGS[arm][1],rnc_weight=BETAS[arm])
    cfg.update(model='RepresentationTeacher',
               unchanged_test74_core_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in core_files},
               vendor_loss_sha256=hashlib.sha256((HERE/'vendor/rnc_loss_official.py').read_bytes()).hexdigest(),
               ridge_source_sha256=hashlib.sha256((ROOT/'tests/fold_difficulty_analysis/pathology_stage5/ridge.py').read_bytes()).hexdigest(),
               main_trainer_sha256=hashlib.sha256((ROOT/'pact_train.py').read_bytes()).hexdigest(),
               risk_head='256->128->1; hidden LayerNorm/ReLU/Dropout0.25',
               arms=list(ARMS),
               pooling='max along 25 fused tokens, retaining 256 channels',
               survrnc_betas=BETAS,official_revision='67429760c99bc707baf8b57f30fe125a56e11a5b',
               fusion='cat[Q,H] per token; shared Linear512->256/ReLU/Dropout then max pooling',
               alignment='raw dot product before MHA Q/K projections; topK negative log probabilities SUM, no division by K',
               alignment_scale_note='same unnormalized PAMT convention as thesis; different K also changes loss scale',
               reader='original MHA tau=1; unchanged from Test65',
               attention_note='PAMT Top4 lambda0.1 unchanged; all gradients preserved',
               representation_loss='paper-denominator single-view SurvRNC, T2, uncertain0.5, min3events',
               pathology_pool='use projected pathology queries [B,25,256]',
               initialization_matching='shared upstream weights and post-construction RNG identical across arms; independent full training',
               auxiliary_outputs='zero placeholders for trainer compatibility; no auxiliary heads',
               patch_order='unchanged saved EAGLE Top25 feature row order',
               initialization='all trainable modules new; no downstream unimodal weights',
               selection='Outer Val C-index; first best; not nested CV',
               train_metric='epoch log is online; final Train metrics recomputed in eval',
               radiomics_filter='existing globally X-filtered 413 features; train-only Z-score',
               source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in HERE.glob('*.py')})
    return cfg
