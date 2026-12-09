"""Audit teacher targets and compare CT-only reproduction under matched conditions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedShuffleSplit
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from ct_radiomics_train import fit_folds, load_training_risks
from dataset import RadiomicsDataset, build_dataloader, cox_batch_sizes, load_radiomics_cohort, load_radiomics_features
from loss import risk_set_listwise_kd, survival_loss
from model.radiomics import DeepSurv
from utils import seed_everything
import yaml

THESIS = HERE.parent
OLD = THESIS / 'GPU统一重训/历史教师_PAMT_Top2_w10/结果'
NEW = THESIS / '03_病理CT教师/结果'
ORIGINAL = ROOT / 'tests/65_token_concat_max_pamt/results/k4_w0.1'
SEARCH = THESIS / 'Test65学生参数搜索'
MODELS = {
    'ct': THESIS / '02_单模态CT/结果',
    'old_teacher': OLD, 'new_teacher': NEW,
    'old_kl': THESIS / '04_CT学生_KL/结果',
    'new_kl_matched': SEARCH / 'results/w10_t8',
    'new_kl_best': SEARCH / 'results/w0.5_t2',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    configs = [yaml.safe_load((path / 'run_config.yaml').read_text()) for path in (OLD, NEW)]
    old, new = configs
    if (old['alignment_topk'], old['alignment_weight'], new['source_arm'],
            new['alignment_topk'], new['alignment_weight']) != (2, 10., 'k4_w0.1', 4, .1):
        raise ValueError('Unexpected teacher configurations')
    for key in ('cohort', 'feature'):
        asset = Path(new['cohort_csv' if key == 'cohort' else 'feature_file'])
        if digest(asset) != new[key + '_sha256'] or new[key + '_sha256'] != old[key + '_sha256']:
            raise ValueError(f'Mismatched {key} inputs')
    cohort = load_radiomics_cohort(new['cohort_csv'])
    features = load_radiomics_features(new['feature_file'], cohort)
    if (len(cohort), int(cohort.event.sum()), features.shape[1]) != (721, 251, 413):
        raise ValueError('Unexpected cohort')
    manifest = json.loads((SEARCH / 'experiment.json').read_text())
    for fold in range(5):
        relative = f'fold_{fold}/train_predictions.csv'
        if digest(NEW / relative) != digest(ORIGINAL / relative) or digest(NEW / relative) != manifest['teacher_target_sha256'][relative]:
            raise ValueError(f'New teacher target mismatch in fold {fold}')
        for folder in (OLD, NEW):
            load_training_risks(folder / relative, cohort.loc[cohort.split.ne(fold)])
    return cohort, features


def pair_stats(risk, time, event):
    # Harrell comparability, including an event and a censoring at the same time.
    i, j = np.where(event[:, None] & ((time[:, None] < time) | ((time[:, None] == time) & ~event)))
    diff = risk[i] - risk[j]
    score = np.where(np.abs(diff) <= 1e-8, .5, diff > 0)
    return [(group, int(mask.sum()), float(score[mask].mean()))
            for group, mask in [('overall', np.ones(len(i), dtype=bool)), ('EE', event[j]), ('EC', ~event[j])]]


def batches(n, seed):
    indices = np.random.default_rng(seed).permutation(n)
    return np.split(indices, np.cumsum(cox_batch_sizes(n, 32))[:-1])


def normalized_entropy(risk, time, event, groups):
    entropy = []
    for group in groups:
        for i in group[event[group]]:
            logits = risk[group[time[group] >= time[i]]] / 8.
            if len(logits) > 1:
                weights = np.exp(logits - logits.max())
                p = weights / weights.sum()
                entropy.append(-np.dot(p, np.log(p)) / np.log(len(p)))
    return float(np.mean(entropy))


def predict(model, loader, device):
    with torch.no_grad():
        values = [model(ct.to(device)).flatten().cpu().numpy() for ct, *_ in loader]
    return np.concatenate(values)


def diagnose(cohort, features):
    from sksurv.metrics import concordance_index_censored
    device = torch.device('cuda')
    statistics, correlations, pairs, gradients = [], [], [], []
    for fold in range(5):
        train = np.flatnonzero(cohort.split.ne(fold))
        for split, indices in [('train', train), ('val', np.flatnonzero(cohort.split.eq(fold)))]:
            patients = cohort.iloc[indices]
            time, event = patients.time.to_numpy(np.float32), patients.event.to_numpy(bool)
            risks = {}
            groups = batches(len(indices), 123 + fold)
            for name, folder in MODELS.items():
                predictions = pd.read_csv(folder / f'fold_{fold}/{split}_predictions.csv', dtype={'case_id': str})
                predictions = predictions.set_index('case_id', verify_integrity=True)
                if set(predictions.index) != set(patients.case_id):
                    raise ValueError(f'Patient mismatch for {name}, {fold}, {split}')
                predictions = predictions.loc[patients.case_id]
                np.testing.assert_array_equal(predictions['dfs.month'].to_numpy(np.float32), time)
                np.testing.assert_array_equal(predictions['dfs.status'].to_numpy(bool), event)
                risk = risks[name] = predictions.risk_score.to_numpy()
                q05, q50, q95 = np.quantile(risk, [.05, .5, .95])
                statistics.append(dict(fold=fold, split=split, model=name, mean=risk.mean(),
                                       sd=risk.std(), q05=q05, median=q50, q95=q95,
                                       normalized_entropy_t8=normalized_entropy(risk, time, event, groups)))
                for group, n, cindex in pair_stats(risk, time, event):
                    if group == 'overall':
                        np.testing.assert_allclose(cindex, concordance_index_censored(event, time, risk)[0], atol=1e-12)
                    pairs.append(dict(fold=fold, split=split, model=name, group=group, pairs=n, cindex=cindex))
            comparisons = [('old_teacher', 'new_teacher'), ('ct', 'old_teacher'),
                           ('ct', 'new_teacher'), ('old_teacher', 'old_kl'),
                           ('new_teacher', 'new_kl_matched'), ('new_teacher', 'new_kl_best'),
                           ('ct', 'new_kl_best')]
            for a, b in comparisons:
                correlations.append(dict(fold=fold, split=split, a=a, b=b,
                                         spearman=spearmanr(risks[a], risks[b]).statistic))
            if split != 'train':
                continue
            data = RadiomicsDataset(cohort, features, train)
            loader = build_dataloader(data, train, batch_size=32, num_workers=0)
            for arm, checkpoint in [
                ('old', THESIS / '04_CT学生_KL/模型与配置'),
                ('new', SEARCH / 'checkpoints/w10_t8'),
            ]:
                model = DeepSurv(input_dim=413, dropout=.25).to(device).eval()
                path = checkpoint / f'fold_{fold}/best_model.pth'
                model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                np.testing.assert_allclose(predict(model, loader, device), risks[f'{arm}_kl' if arm == 'old' else 'new_kl_matched'],
                                           atol=2e-5, rtol=1e-5)
                params = tuple(model.parameters())
                rows = []
                for group in groups:
                    if not event[group].any():
                        continue
                    risk = model(data.features[train[group]].to(device))
                    t = torch.as_tensor(time[group], device=device)
                    e = torch.as_tensor(event[group], device=device)
                    ref = torch.as_tensor(risks[arm + '_teacher'][group], device=device, dtype=risk.dtype)
                    cox = survival_loss(risk, t, e, loss_type='cox')
                    kd = risk_set_listwise_kd(risk, ref, t, e, 8.)
                    gc = torch.cat([v.flatten() for v in torch.autograd.grad(cox, params, retain_graph=True)])
                    gk = torch.cat([v.flatten() for v in torch.autograd.grad(10 * kd, params)])
                    nc, nk = gc.norm(), gk.norm()
                    if nc > 0 and nk > 0:
                        rows.append([float((gc @ gk) / (nc * nk)), float(nc), float(nk)])
                array = np.asarray(rows)
                gradients.append(dict(fold=fold, teacher=arm, batches=len(rows), mean_cosine=array[:, 0].mean(),
                                      negative_fraction=(array[:, 0] < 0).mean(),
                                      cox_grad_norm=array[:, 1].mean(), weighted_kd_grad_norm=array[:, 2].mean()))
    for name, rows in [('risk_distribution', statistics), ('risk_spearman', correlations),
                       ('pair_metrics', pairs), ('gradient_metrics', gradients)]:
        pd.DataFrame(rows).to_csv(HERE / f'{name}.csv', index=False)
    (HERE / 'target_verification.json').write_text(json.dumps(
        dict(folds=5, matched_original_test65=True, matched_search_manifest=True,
             patient_ids_and_outcomes_checked=True, matched_ct_feature_and_cohort_hashes=True), indent=2) + '\n')


def kd_only(arm, cohort, features):
    device = torch.device('cuda')
    rows = []
    for fold in range(5):
        outer_train = np.flatnonzero(cohort.split.ne(fold))
        patients = cohort.iloc[outer_train]
        targets = load_training_risks((OLD if arm == 'old' else NEW) / f'fold_{fold}/train_predictions.csv', patients)
        fit, test = next(StratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=123 + fold)
                         .split(outer_train, patients.event))
        fit, test = outer_train[fit], outer_train[test]
        seed_everything(123)
        data = RadiomicsDataset(cohort, features, fit)
        training = build_dataloader(data, fit, batch_size=32, shuffle=True, merge_tail=True, num_workers=0)
        model = DeepSurv(input_dim=413, dropout=.25).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        for _ in range(30):
            model.train()
            for ct, event, time, ids in training:
                risk = model(ct.to(device))
                target = risk.new_tensor([targets[i] for i in ids])
                loss = 10 * risk_set_listwise_kd(risk, target, time.to(device), event.to(device), 8.)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite KD loss')
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        for subset, indices in [('fit', fit), ('holdout', test)]:
            loader = build_dataloader(data, indices, batch_size=32, num_workers=0)
            risk = predict(model, loader, device)
            ref = np.array([targets[i] for i in cohort.iloc[indices].case_id])
            rho = spearmanr(risk, ref).statistic
            print(arm, fold, subset, len(indices), f'spearman={rho:.4f}', flush=True)
            rows.append(dict(teacher=arm, fold=fold, subset=subset, patients=len(indices),
                             spearman=rho, reference_sd=ref.std(), student_sd=risk.std()))
    pd.DataFrame(rows).to_csv(HERE / f'kd_only_{arm}.csv', index=False)


def mse(weight, cohort, features):
    teacher = yaml.safe_load((NEW / 'run_config.yaml').read_text())
    config = {key: teacher[key] for key in ('seed', 'lr', 'weight_decay', 'dropout',
              'num_epochs', 'patience', 'batch_size', 'survival_loss', 'cohort_sha256',
              'feature_sha256')}
    targets = json.loads((SEARCH / 'experiment.json').read_text())['teacher_target_sha256']
    config.update(teacher='Test65 k4_w0.1', teacher_results=str(NEW), target_sha256=targets,
                  device='cuda', alpha_kd=weight, distill_mode='mse', kd_only=False,
                  model='radiomics_student', hidden_dims=[128, 64])
    tag = f'mse_w{weight}'
    destination = HERE / 'results' / tag
    fit_folds(cohort, features, destination, HERE / 'checkpoints' / tag,
              SimpleNamespace(**config), torch.device('cuda'), run_config=config)
    (destination / 'completed.json').write_text(json.dumps(dict(folds=5, device='cuda')) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('diagnose', 'old', 'new', 'mse'))
    parser.add_argument('--weight', type=int, choices=(1, 5, 10))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    cohort, features = load_inputs()
    if args.task == 'diagnose':
        diagnose(cohort, features)
    elif args.task == 'mse':
        if args.weight is None:
            parser.error('mse requires --weight')
        mse(args.weight, cohort, features)
    else:
        kd_only(args.task, cohort, features)


if __name__ == '__main__':
    main()
