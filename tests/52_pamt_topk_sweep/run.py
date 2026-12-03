"""Thesis-matched teacher sweeps; experiment-local variable-size bags only."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import h5py
import numpy as np
import dataset
from model.radiomics import RadiomicsTeacher
from loss.pamt_alignment import pamt_alignment_loss

HERE = Path(__file__).resolve().parent
PATCH_HOME = ROOT / 'tests/53_eagle_patch_count_sweep'
COHORT = ROOT / 'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURES = Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')


class VariableTeacher(RadiomicsTeacher):
    def forward(self, ct, pa, return_attention=False):
        if (ct.ndim != 2 or pa.ndim != 3 or pa.shape[-1] != 1280
                or pa.shape[1] < 1 or ct.shape[0] != pa.shape[0]
                or self.fusion_type != 'crossattention' or self.pa_l2_normalize):
            raise ValueError('Expected raw variable-size EAGLE bags and Cross-Attention')
        risk_pa, feature_pa, _, patches = self.pa_branch(pa, return_patch_features=True)
        tokens = torch.stack([enc(ct[:, ids]) for enc, ids in
                              zip(self.ct_encoders, self.feature_groups.values())], dim=1)
        queries = self.pa_projection(patches)
        guided, weights = self.coattn(queries, tokens, tokens, need_weights=return_attention)
        pooled = (guided * self.cross_pool(guided).softmax(dim=1)).sum(dim=1)
        result = (self.fusion(pooled, feature_pa),
                  self.ct_risk(tokens.mean(dim=1)).squeeze(-1), risk_pa)
        if self.alignment_topk is not None:
            result = (*result, pamt_alignment_loss(queries, tokens, topk=self.alignment_topk))
        return (*result, weights) if return_attention else result


class VariableDataset(dataset.RadiomicsDataset):
    def __init__(self, samples, features, train_indices, count):
        super().__init__(samples, features, train_indices)
        self.path_features = []
        for _,row in samples.iterrows():
            full = dataset.load_path_feature(row.pa_path, 1280)
            if 'selection_path' in samples:
                with h5py.File(row.selection_path) as h:
                    scores = h['all_chief_scores'][:]
                if len(scores) != len(full):
                    raise ValueError('CHIEF scores and full Virchow2 features are not aligned')
                indices = np.argsort(-scores, kind='stable')[:count].copy()
                self.path_features.append(full[torch.from_numpy(indices)])
            else:
                self.path_features.append(full[:count])
        if any(not len(x) or len(x) > count for x in self.path_features):
            raise ValueError('Invalid selected patch count')

    def __getitem__(self, idx):
        ct, event, time, case_id = super().__getitem__(idx)
        return ct, self.path_features[idx], event, time, case_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['topk', 'patches'], required=True)
    ap.add_argument('--value', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    k, count = (a.value, 25) if a.kind == 'topk' else (2, a.value)
    if not 1 <= k <= 7 or count not in [10,25,50,100,200,500]:
        ap.error('Unsupported setting')
    home = HERE if a.kind == 'topk' else PATCH_HOME
    tag = f'topk_{k}' if a.kind == 'topk' else f'patches_{count}'
    if a.smoke:
        home = home / 'smoke'
    result, checkpoints = home/'results'/tag, home/'checkpoints'/tag
    import ct_radiomics_train as training
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; refusing CPU fallback')
    cohort = dataset.load_radiomics_cohort(COHORT)
    features = dataset.load_radiomics_features(FEATURES, cohort)
    if a.kind == 'patches':
        if not (PATCH_HOME/'private/features_complete.json').exists():
            raise RuntimeError('Feature extraction not verified')
        source = Path('/home/gly001/cqj/data/lung_cancer/pathology/virchow/virchow2')
        selection = Path('/home/gly001/cqj/EAGLE/output/pa_ct_surv/eagle_stamp_top25_virchow2/selections')
        cohort['pa_path'] = [str(source/f'{pid}.h5') for pid in cohort.pa_id]
        cohort['selection_path'] = [str(selection/pid/'selection.h5') for pid in cohort.pa_id]
    args = SimpleNamespace(num_epochs=1 if a.smoke else 30, patience=10, lr=1e-4,
        weight_decay=5e-4, batch_size=32, cox_batch_size=32, dropout=.25, seed=123,
        survival_loss='cox', lambda_ct=0., lambda_pa=0., fusion_type='crossattention',
        radiomics_grouping='class', pa_l2_normalize=False, pa_model='abmil',
        alignment_weight=10., alignment_topk=k)
    original_loader = training.build_dataloader
    def loader(*pos, **kw):
        # Variable length bags must not be padded into the Attention softmax.
        # Training already uses one patient/forward; Cox still accumulates 32.
        kw['batch_size'] = 1
        return original_loader(*pos, **kw)
    original_splits = training.cv_splits
    def splits(c):
        pairs = list(original_splits(c))
        return pairs[:1] if a.smoke else pairs
    config = dict(vars(args), patch_count=count, kind=a.kind, device='cuda',
        protocol='v8 original five folds; Outer Val C-index checkpoint selection, not nested',
        initialization='new downstream modules; fixed public Virchow2 features; no unimodal warmstart',
        alignment='original summed TopK loss; dot similarity; temperature1',
        insufficient_patches='use all available; no duplicate or padding',
        cohort_sha256=hashlib.sha256(COHORT.read_bytes()).hexdigest(),
        feature_sha256=hashlib.sha256(FEATURES.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__), ROOT/'pact_train.py', ROOT/'model/radiomics.py',
                                 ROOT/'ct_radiomics_train.py', ROOT/'loss/pamt_alignment.py']})
    with patch.object(training, 'RadiomicsPaDataset',
                      lambda s,f,t: VariableDataset(s,f,t,count)), \
         patch.object(training, 'RadiomicsTeacher', VariableTeacher), \
         patch.object(training, 'build_dataloader', loader), \
         patch.object(training, 'cv_splits', splits):
        training.fit_folds(cohort, features, result, checkpoints, args,
                           torch.device('cuda'), run_config=config)
    (result/'completed.json').write_text(json.dumps(dict(folds=1 if a.smoke else 5,
        patch_count=count, alignment_topk=k, smoke=a.smoke)))


if __name__ == '__main__':
    main()
