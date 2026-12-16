"""Run the v7 teacher PAMT grid and summarize completed five-fold runs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import torch
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
BASE = 'eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
COHORT = ROOT / 'data/eagle/top25/all_label_roi64.csv'
FEATURES = Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
GRID = list(product((1, 2, 4, 7), (.1, 1, 5, 10)))
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def paths(k, weight):
    tag = BASE + (f'_pamtalignk{k}_w{weight:g}' if weight else '')
    return tuple(ROOT / kind / 'pact_v7/pact_radiomics' / tag for kind in
                 ('results', 'checkpoints', 'logs'))


def complete(path):
    marker = path / 'completed.json'
    return marker.is_file() and json.loads(marker.read_text()).get('folds') == 5


def train(setting):
    k, weight = setting
    result, checkpoint, log = paths(k, weight)
    log = log.with_name(log.name + '.log')
    if complete(result):
        print(f'REUSE K={k} weight={weight:g}', flush=True)
        return True
    if result.exists() or checkpoint.exists() or log.exists():
        print(f'FAILED K={k} weight={weight:g}: incomplete output already exists', flush=True)
        return False
    command = [
        sys.executable, '-u', str(ROOT / 'pact_radiomics_train.py'), '--device', 'cuda',
        '--cohort_csv', str(COHORT), '--feature_file', str(FEATURES),
        '--fusion_type', 'crossattention', '--radiomics_grouping', 'class',
        '--pa_model', 'abmil', '--pa_l2_normalize', '0', '--alignment_topk', str(k),
        '--alignment_weight', str(weight), '--dropout', '.25', '--num_epochs', '30',
        '--patience', '10', '--lr', '1e-4', '--weight_decay', '5e-4',
        '--batch_size', '32', '--seed', '123', '--results_root', str(result),
        '--checkpoint_root', str(checkpoint),
    ]
    with log.open('x') as output:
        with subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT) as child:
            print(f'START K={k} weight={weight:g} pid={child.pid}', flush=True)
            code = child.wait()
    success = code == 0 and complete(result)
    print(f'{"DONE" if success else "FAILED"} K={k} weight={weight:g} exit={code}', flush=True)
    return success


def summarize(settings, config):
    labels = ['case_id', 'fold', 'dfs.month', 'dfs.status']
    base = paths(0, 0)[0]
    reference = pd.read_csv(base / 'oof_predictions.csv', dtype={'case_id': str})[labels].sort_values('case_id').reset_index(drop=True)
    fold_tables = []
    for k, weight in settings:
        result = paths(k, weight)[0]
        run = yaml.safe_load((result / 'run_config.yaml').read_text())
        for key in ('cohort_sha256', 'feature_sha256', 'radiomics_groups', 'feature_names', 'fusion_type',
                    'pa_model', 'pa_l2_normalize', 'seed', 'lr', 'dropout', 'weight_decay', 'batch_size',
                    'num_epochs', 'patience', 'protocol', 'device'):
            if run[key] != config[key]:
                raise ValueError(f'{result.name} differs from baseline on {key}')
        if weight and (run['alignment_weight'], run['alignment_topk']) != (weight, k):
            raise ValueError(f'Unexpected PAMT settings in {result}')
        identity = pd.read_csv(result / 'oof_predictions.csv', dtype={'case_id': str})[labels].sort_values('case_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(identity, reference)
        metrics = pd.read_csv(result / 'metrics.csv', dtype={'fold': str})
        folds = metrics.loc[metrics.fold.isin(list('01234')), ['fold', *METRICS]].copy()
        if sorted(folds.fold) != list('01234') or not folds[METRICS].notna().all().all():
            raise ValueError(f'Incomplete fold metrics in {result}')
        fold_tables.append(folds.assign(top_k=k, weight=weight))

    folds = pd.concat(fold_tables, ignore_index=True)
    groups = folds.groupby(['top_k', 'weight'])[METRICS]
    means = groups.mean()
    summary = means.join(groups.std().add_suffix('_sd'))
    for col in METRICS:
        summary[f'delta_{col}'] = means[col] - means.loc[(0, 0), col]
    summary = summary.sort_values('val_cindex', ascending=False)
    folds.to_csv(OUT / 'fold_metrics.csv', index=False)
    summary.to_csv(OUT / 'summary.csv')
    (OUT / 'report.md').write_text(
        '# Pact v7 PAMT grid\n\n'
        'TopK 0 and weight 0 denote the original Cox-only teacher. Checkpoints are selected on the v7 validation folds, '
        'so ranking the grid by the same folds gives exploratory internal validation results. '
        'Deltas are relative to the Cox-only teacher.\n\n'
        + summary.reset_index().to_markdown(index=False, floatfmt='.4f') + '\n',
        encoding='utf-8',
    )


def main():
    base = paths(0, 0)[0]
    config = yaml.safe_load((base / 'run_config.yaml').read_text())
    for path, key in ((COHORT, 'cohort_sha256'), (FEATURES, 'feature_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[key]:
            raise ValueError(f'Input differs from the v7 baseline: {path}')
    if not complete(base) or not complete(paths(2, 10)[0]):
        raise RuntimeError('The archived baseline and K=2 weight=10 run are required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    print(f'GPU={torch.cuda.get_device_name()} | 4 workers', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        success = list(pool.map(train, GRID))
    summarize([(0, 0), *(setting for setting, ok in zip(GRID, success, strict=True) if ok)], config)
    if not all(success):
        raise RuntimeError(f'{success.count(False)} settings failed. See supervisor and per-run logs.')
    print('COMPLETE: 16 PAMT settings plus baseline', flush=True)


if __name__ == '__main__':
    main()
