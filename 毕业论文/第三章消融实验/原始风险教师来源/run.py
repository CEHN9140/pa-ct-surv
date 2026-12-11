"""Compare frozen teacher raw risks under the archived v8 CT student protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[1]
sys.path.insert(0, str(THESIS.parent))

from ct_radiomics_train import fit_folds, load_training_risks
from dataset import cv_splits, load_radiomics_cohort, load_radiomics_features

BASELINE = THESIS / '02_单模态CT/结果'
OURS = THESIS / '04_CT学生_KL/结果'
SOURCES = {'B': BASELINE, 'C': THESIS / '01_单模态病理/结果'}
RESULTS = {'A': BASELINE, 'B': HERE / 'B/结果', 'C': HERE / 'C/结果', 'D': OURS}
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def inputs():
    cfg = yaml.safe_load((OURS / 'run_config.yaml').read_text())
    for key, name in [('cohort_sha256', 'cohort_csv'), ('feature_sha256', 'feature_file')]:
        if sha256(Path(cfg[name]).read_bytes()).hexdigest() != cfg[key]:
            raise ValueError(f'Inputs differ from archived student: {name}')
    baseline = yaml.safe_load((BASELINE / 'run_config.yaml').read_text())
    for key in ('cohort_sha256', 'feature_sha256', 'hidden_dims', 'seed', 'device', 'lr', 'weight_decay',
                'batch_size', 'dropout', 'patience', 'num_epochs', 'survival_loss'):
        if cfg[key] != baseline[key]:
            raise ValueError(f'Baseline protocol differs: {key}')
    if (cfg['distill_mode'], cfg['alpha_kd'], cfg['kd_temperature'], cfg['kd_only'], cfg['device']) != (
        'listwise_kd', 10.0, 8.0, False, 'cuda'
    ):
        raise ValueError('Unexpected archived listwise student settings')
    return cfg, load_radiomics_cohort(cfg['cohort_csv'])


def fit(arm):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    cfg, cohort = inputs()
    features = load_radiomics_features(cfg['feature_file'], cohort)
    source = SOURCES[arm]
    targets = source if arm == 'B' else HERE / 'C/病理风险映射'
    mapping = cohort.set_index('pa_id', verify_integrity=True).ct_id
    hashes, scales = {}, {}
    for fold, (train, _) in enumerate(cv_splits(cohort)):
        filename = f'fold_{fold}/train_predictions.csv'
        original = source / filename
        aligned = targets / filename
        if arm == 'C':
            # Preserve the original score text and only translate patient identifiers.
            frame = pd.read_csv(original, dtype=str)
            frame['case_id'] = frame.case_id.map(mapping)
            if frame.case_id.isna().any() or frame.case_id.duplicated().any():
                raise ValueError(f'Invalid pathology-to-CT ID mapping in fold {fold}')
            aligned.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(aligned, index=False)
        risks = load_training_risks(aligned, cohort.iloc[train])
        hashes[str(fold)] = sha256(original.read_bytes()).hexdigest()
        scales[str(fold)] = float(np.std(list(risks.values()), ddof=0))
    output, checkpoint = RESULTS[arm], HERE / arm / '模型与配置'
    cfg.update(teacher_source=str(source), teacher_results=str(targets),
               teacher_train_prediction_sha256=hashes, teacher_train_risk_sd=scales,
               kd_target='same-fold original teacher training log-risk keyed by CT patient ID',
               results_root=str(output), checkpoint_root=str(checkpoint),
               gpu_name=torch.cuda.get_device_name(), initialization='new DeepSurv parameters')
    fit_folds(cohort, features, output, checkpoint, SimpleNamespace(**cfg), torch.device('cuda'), run_config=cfg)
    (output / 'completed.json').write_text(json.dumps({'folds': 5, 'patients': len(cohort), 'device': 'cuda'}) + '\n')


def report():
    frames = []
    for arm, folder in RESULTS.items():
        data = pd.read_csv(folder / 'metrics.csv', dtype={'fold': str})
        data = data.loc[data.fold.isin(list('01234')), ['fold', *METRICS]].copy()
        if sorted(data.fold.tolist()) != list('01234') or not np.isfinite(data[METRICS]).all().all():
            raise ValueError(f'Invalid five-fold outputs: {arm}')
        frames.append(data.assign(arm=arm))
    folds = pd.concat(frames, ignore_index=True)
    by_arm = folds.groupby('arm', sort=False)[METRICS]
    mean, sd = by_arm.mean(), by_arm.std(ddof=1)
    folds.to_csv(HERE / 'fold_metrics.csv', index=False)
    mean.add_suffix('_mean').join(sd.add_suffix('_sd')).to_csv(HERE / 'summary.csv')
    comparisons = []
    by_fold = folds.pivot(index='fold', columns='arm')
    for after, before in [('B', 'A'), ('C', 'B'), ('D', 'C'), ('D', 'A'), ('D', 'B')]:
        for metric in METRICS:
            delta = by_fold[metric][after] - by_fold[metric][before]
            comparisons.append({'对照': f'{after} − {before}', '指标': metric,
                                **{f'折 {fold}': value for fold, value in delta.items()},
                                '平均差': delta.mean(), '提高折数': int(delta.gt(0).sum())})
    pairs = pd.DataFrame(comparisons)
    pairs.to_csv(HERE / 'paired_differences.csv', index=False)
    table = pd.DataFrame({
        metric: [f'{a:.4f} ± {b:.4f}' for a, b in zip(mean[metric], sd[metric], strict=True)]
        for metric in METRICS
    }, index=mean.index)
    (HERE / 'report.md').write_text(
        '# 原始风险教师来源对照\n\n'
        'A 为已有 Cox 学生基线，B 和 C 分别使用归档单模态 CT 与病理教师，D 为论文归档病理–CT 教师学生。'
        'B 和 C 合计新训练十折，沿用归档学生的五折数据、初始化、优化、早停及 Risk-set KL 设置。'
        '监督只取同折训练患者的原始风险。病理预测按 v8 对照表映射患者 ID。'
        '各来源风险尺度可能不同，比较反映固定蒸馏设置下的实际迁移表现。'
        '各折按验证 C-index 选轮，表内为均值 ± 样本标准差。\n\n'
        + table.to_markdown() + '\n\n## 逐折差值\n\n'
        + pairs.to_markdown(index=False, floatfmt='.4f') + '\n', encoding='utf-8'
    )


def worker(arm):
    with (HERE / f'{arm}.log').open('w') as log:
        subprocess.run([sys.executable, '-u', __file__, '--arm', arm],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=tuple(SOURCES))
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.arm:
        fit(args.arm)
    else:
        if not args.report_only:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(worker, SOURCES))
        report()
