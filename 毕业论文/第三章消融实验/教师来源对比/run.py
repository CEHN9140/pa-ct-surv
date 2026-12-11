"""Compare the same v8 Risk-set KL student under teachers B, C, and D."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
ABLATION = HERE.parent
THESIS = ABLATION.parent
ROOT = THESIS.parent
sys.path.insert(0, str(ROOT))

from ct_radiomics_train import fit_folds, load_training_risks
from dataset import cv_splits, load_radiomics_cohort, load_radiomics_features

TEST58 = ROOT / 'tests/58_teacher_information_path'
TEACHER_B = TEST58 / 'results/B'
STUDENT_B = HERE / '结果'
METRICS = ['val_cindex', 'auc_36m', 'auc_60m']
STUDENTS = {
    'B': STUDENT_B,
    'C': ABLATION / 'S3/结果',
    'D': THESIS / '04_CT学生_KL/结果',
}
SETTINGS = (
    'alpha_kd', 'kd_temperature', 'distill_mode', 'kd_only', 'seed', 'dropout',
    'batch_size', 'num_epochs', 'patience', 'lr', 'weight_decay', 'device',
    'cohort_sha256', 'feature_sha256',
)


def five_folds(directory):
    table = pd.read_csv(directory / 'metrics.csv', dtype={'fold': str})
    folds = table[table.fold.isin(list('01234'))].set_index('fold', verify_integrity=True)
    if sorted(folds.index) != list('01234'):
        raise ValueError(f'Incomplete five-fold results in {directory}')
    return folds.sort_index()


def train():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the student fit')
    config = yaml.safe_load((STUDENTS['C'] / 'run_config.yaml').read_text())
    full_config = yaml.safe_load((STUDENTS['D'] / 'run_config.yaml').read_text())
    if any(config[key] != full_config[key] for key in SETTINGS):
        raise ValueError('S3 and S4 student training settings differ')
    teacher_config = json.loads((TEST58 / 'experiment_config.json').read_text())['variants']['B']
    if teacher_config['alignment_weight'] != 0.0 or teacher_config['device'] != 'cuda':
        raise ValueError('Expected the completed joint Test58-B uniform-readout teacher')
    cohort_csv, feature_file = map(Path, (config['cohort_csv'], config['feature_file']))
    for name, file in (('cohort_sha256', cohort_csv), ('feature_sha256', feature_file)):
        if sha256(file.read_bytes()).hexdigest() != config[name] or config[name] != teacher_config[name]:
            raise ValueError(f'Inputs do not match the archived teacher and students: {name}')

    cohort = load_radiomics_cohort(cohort_csv)
    features = load_radiomics_features(feature_file, cohort)
    archived_teacher = pd.read_csv(TEST58 / 'fold_metrics.csv', dtype={'fold': str})
    reference = archived_teacher[archived_teacher.variant.eq('B')].set_index('fold').sort_index()
    np.testing.assert_allclose(five_folds(TEACHER_B)[METRICS], reference[METRICS], atol=1e-12, rtol=0)
    sources = {}
    for fold, (tr, va) in enumerate(cv_splits(cohort)):
        folder = TEACHER_B / f'fold_{fold}'
        done = json.loads((folder / 'completed.json').read_text())
        if (done['variant'], done['fold'], done['device']) != ('B', fold, 'cuda'):
            raise ValueError(f'Unexpected teacher provenance for fold {fold}')
        file = folder / 'train_predictions.csv'
        risks = load_training_risks(file, cohort.iloc[tr])
        if set(risks).intersection(cohort.iloc[va].case_id):
            raise ValueError('Teacher targets overlap outer validation cases')
        sources[f'fold_{fold}'] = sha256(file.read_bytes()).hexdigest()

    weights = HERE / '模型与配置'
    config.update(teacher_results=str(TEACHER_B), teacher_variant='Test58-B',
                  teacher_train_prediction_sha256=sources, results_root=str(STUDENT_B),
                  checkpoint_root=str(weights), gpu_name=torch.cuda.get_device_name(),
                  hidden_dims=[128, 64])
    fit_folds(cohort, features, STUDENT_B, weights, SimpleNamespace(**config), torch.device('cuda'),
              run_config=config)
    (STUDENT_B / 'completed.json').write_text(json.dumps({'folds': 5, 'patients': len(cohort),
                                                            'device': 'cuda'}) + '\n')


def report():
    teacher = pd.read_csv(TEST58 / 'fold_metrics.csv', dtype={'fold': str})
    folds = []
    for variant, directory in STUDENTS.items():
        scores = five_folds(directory)[METRICS]
        selected = teacher.loc[teacher.variant.eq(variant)].set_index('fold', verify_integrity=True)
        if set(selected.index) != set(scores.index):
            raise ValueError(f'Teacher-student fold mismatch: {variant}')
        folds.append(scores.add_prefix('student_').join(selected[METRICS].add_prefix('teacher_'))
                     .assign(teacher=variant).reset_index())
    folds = pd.concat(folds, ignore_index=True)
    columns = [f'{role}_{metric}' for role in ('teacher', 'student') for metric in METRICS]
    grouped = folds.groupby('teacher', sort=False)[columns]
    mean, sd = grouped.mean(), grouped.std(ddof=1)
    folds.to_csv(HERE / 'fold_metrics.csv', index=False)
    mean.add_suffix('_mean').join(sd.add_suffix('_sd')).to_csv(HERE / 'summary.csv')
    paired = []
    students = folds.pivot(index='fold', columns='teacher')
    for other in ('C', 'D'):
        for metric in METRICS:
            values = students[f'student_{metric}']
            delta = values['B'] - values[other]
            paired.append({'差值': f'B − {other}', '指标': metric, **{f'折 {f}': x for f, x in delta.items()},
                           '平均差': delta.mean(), 'B 更高折数': int(delta.gt(0).sum())})
    pairs = pd.DataFrame(paired)
    pairs.to_csv(HERE / 'paired_differences.csv', index=False)
    table = pd.DataFrame({key: [f'{x:.4f} ± {y:.4f}' for x, y in zip(mean[key], sd[key], strict=True)]
                          for key in columns}, index=mean.index)
    (HERE / 'report.md').write_text(
        '# 蒸馏教师来源对照\n\n'
        'B 为七类 Token 均匀读出，保留 Value 与输出投影。C 为 Cross-Attention，D 为 Cross-Attention + PAMT。'
        '学生使用相同的 v8 五折、413→128→64→1、Cox 加风险集 KL、温度 8 和权重 10。'
        'B 组新增训练，C 与 D 复用已有结果。教师监督仅取同折训练患者的已保存风险。'
        '各折按外层验证 C-index 选轮。表中报告均值 ± 样本标准差。\n\n'
        + table.to_markdown() + '\n\n## 同折学生差值\n\n'
        + pairs.to_markdown(index=False, floatfmt='.4f') + '\n', encoding='utf-8'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report-only', action='store_true')
    if not parser.parse_args().report_only:
        train()
    report()
