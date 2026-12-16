"""Run and summarize the 25 Pact v7 Risk-set KL student settings."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
TEACHER = ROOT / 'results/pact_v7/pact_radiomics/eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4_pamtalignk7_w0.1'
REFERENCE = OUT.parent / 'radiomics_class_pal20_deepsurv_listwise_kd5_t1_lr1e-3'
SETTINGS = list(product((0.1, 0.5, 1, 5, 10), (1, 2, 4, 8, 10)))
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']
LABELS = ['case_id', 'fold', 'dfs.month', 'dfs.status']


def train(setting):
    weight, temperature = setting
    tag = f'w{weight:g}_t{temperature}'
    result = OUT / 'runs' / tag
    checkpoint = ROOT / 'checkpoints/pact_v7/ct_student_radiomics' / OUT.name / tag
    log = OUT / 'logs' / f'{tag}.log'
    if (result / 'completed.json').is_file():
        print(f'REUSE {tag}', flush=True)
        return True
    if result.exists() or checkpoint.exists() or log.exists():
        print(f'FAILED {tag}: incomplete output already exists', flush=True)
        return False
    command = [
        sys.executable, '-u', 'ct_radiomics_train.py', '--device', 'cuda',
        '--cohort_csv', 'data/eagle/top25/all_label_roi64.csv', '--teacher_results', str(TEACHER),
        '--distill_mode', 'listwise_kd', '--alpha_kd', str(weight),
        '--kd_temperature', str(temperature), '--lr', '1e-3', '--batch_size', '32',
        '--dropout', '.25', '--weight_decay', '5e-4', '--num_epochs', '30',
        '--patience', '10', '--seed', '123', '--results_root', str(result),
        '--checkpoint_root', str(checkpoint),
    ]
    with log.open('x') as stream:
        with subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT) as child:
            print(f'START {tag} pid={child.pid}', flush=True)
            code = child.wait()
    success = code == 0 and (result / 'completed.json').is_file()
    print(f'{"DONE" if success else "FAILED"} {tag} exit={code}', flush=True)
    return success


def identities(path):
    return (pd.read_csv(path / 'oof_predictions.csv', dtype={'case_id': str})[LABELS]
            .sort_values(['fold', 'case_id']).reset_index(drop=True))


def fold_metrics(path):
    frame = pd.read_csv(path / 'metrics.csv', dtype={'fold': str})
    folds = frame.loc[frame.fold.isin(list('01234')), ['fold', *METRICS]].copy()
    if sorted(folds.fold) != list('01234') or not np.isfinite(folds[METRICS]).all().all():
        raise ValueError(f'Invalid five-fold metrics: {path.name}')
    return folds


def summarize(settings, teacher_config):
    reference = identities(TEACHER)
    pd.testing.assert_frame_equal(identities(REFERENCE), reference)
    rows = []
    for weight, temperature in settings:
        result = OUT / 'runs' / f'w{weight:g}_t{temperature}'
        config = yaml.safe_load((result / 'run_config.yaml').read_text())
        for key, value in dict(device='cuda', distill_mode='listwise_kd', alpha_kd=weight,
                               kd_temperature=temperature, hidden_dims=[128, 64], lr=.001,
                               seed=123, batch_size=32, dropout=.25, weight_decay=.0005,
                               num_epochs=30, patience=10, kd_only=False,
                               teacher_results=str(TEACHER)).items():
            if config.get(key) != value:
                raise ValueError(f'{result.name} differs on {key}')
        for key in ('cohort_sha256', 'feature_sha256'):
            if config[key] != teacher_config[key]:
                raise ValueError(f'{result.name} differs from teacher on {key}')
        pd.testing.assert_frame_equal(identities(result), reference)
        rows.append(fold_metrics(result).assign(kd_weight=weight, temperature=temperature))
    folds = pd.concat(rows, ignore_index=True)
    group = folds.groupby(['kd_weight', 'temperature'])[METRICS]
    means = group.mean()
    summary = means.join(group.std().add_suffix('_sd'))
    historical = fold_metrics(REFERENCE).set_index('fold')
    for col in METRICS:
        summary[f'delta_vs_historical_{col}'] = means[col] - historical[col].mean()
        folds[f'delta_vs_historical_{col}'] = folds[col] - folds.fold.map(historical[col])
    summary.sort_values('val_cindex', ascending=False, inplace=True)
    folds.to_csv(OUT / 'fold_metrics.csv', index=False)
    summary.to_csv(OUT / 'summary.csv')
    (OUT / 'report.md').write_text(
        '# Pact v7 CT student Risk-set KL grid\n\n'
        'Teacher PAMT Top7, weight 0.1. Students use the original v7 folds and training-fold teacher risks. '
        'The historical CPU student is a reference. Differences can reflect both training device and teacher. '
        'Ranking uses the same validation folds that select checkpoints.\n\n'
        f'Completed settings: {len(settings)}/{len(SETTINGS)}.\n\n'
        + summary.reset_index().to_markdown(index=False, floatfmt='.4f') + '\n', encoding='utf-8',
    )


def main():
    marker = json.loads((TEACHER / 'completed.json').read_text())
    teacher_config = yaml.safe_load((TEACHER / 'run_config.yaml').read_text())
    if marker != {'folds': 5, 'patients': 721} or (
        teacher_config['alignment_topk'], teacher_config['alignment_weight']
    ) != (7, .1):
        raise ValueError('Unexpected teacher provenance')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    (OUT / 'logs').mkdir(exist_ok=True)
    print(f'GPU={torch.cuda.get_device_name()} | 5 workers', flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        status = list(pool.map(train, SETTINGS))
    successful = [setting for setting, ok in zip(SETTINGS, status, strict=True) if ok]
    if successful:
        summarize(successful, teacher_config)
    if not all(status):
        raise RuntimeError(f'{status.count(False)} settings failed. See individual logs.')
    print('COMPLETE: 25 settings and 125 folds', flush=True)


if __name__ == '__main__':
    main()
