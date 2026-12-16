"""Audit fold assignments and build v7 thesis tables and pooled KM figures."""
import json

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
import yaml

from __main__ import (HERE, V7, BASE_TAG, PA, RESNET, CROSS, TEACHER, STUDENT, FUSIONS,
                      CLASSIC, TABULAR, IMAGE, METRICS, audit_path, read_aligned, result, cv_fold_indices)

FUSION_PATHS = {name: V7 / 'pact_radiomics' / BASE_TAG.format(tag) for name, tag in FUSIONS.items()}


def audit_reused(cohort):
    config = yaml.safe_load((CROSS / 'run_config.yaml').read_text())
    for name, path in FUSION_PATHS.items():
        found = yaml.safe_load((path / 'run_config.yaml').read_text())
        for key in ('cohort_sha256', 'feature_sha256', 'lr', 'weight_decay', 'batch_size',
                    'seed', 'dropout', 'num_epochs', 'patience', 'pa_l2_normalize', 'lambda_ct', 'lambda_pa'):
            if found[key] != config[key]:
                raise ValueError(f'{name} baseline differs on {key}')
        assert not found.get('alignment_weight', 0)
        audit_path(path, cohort)
    for path, key in ((PA, 'pa_id'), (RESNET, 'ct_id'), (TEACHER, 'ct_id'), (STUDENT, 'ct_id')):
        audit_path(path, cohort, key)
    teacher = yaml.safe_load((TEACHER / 'run_config.yaml').read_text())
    student = yaml.safe_load((STUDENT / 'run_config.yaml').read_text())
    assert (teacher['alignment_topk'], teacher['alignment_weight']) == (7, .1)
    assert (student['alpha_kd'], student['kd_temperature'], student['device']) == (10, 4, 'cuda')
    assert student['teacher_results'].endswith(TEACHER.name)
    print('Verified archived v7 main models, fusion models and ResNet-18 by patient, outcome and fold.', flush=True)


def archived(path):
    frame = pd.read_csv(path / 'metrics.csv', dtype={'fold': str})
    frame = frame.loc[frame.fold.isin(list('01234')), ['fold', *METRICS]].copy()
    if sorted(frame.fold) != list('01234') or not np.isfinite(frame[METRICS]).all().all():
        raise ValueError(f'Incomplete fold metrics in {path}')
    frame.fold = frame.fold.astype(int)
    return frame


def measured(cohort, fold, rt, rv):
    yt, yv = [Surv.from_arrays(cohort.event.iloc[idx].to_numpy(bool),
                               cohort.time.iloc[idx].to_numpy(np.float32))
              for idx in cv_fold_indices(cohort, fold)]
    rt, rv = np.asarray(rt), np.asarray(rv)
    at_horizon = rv if rv.ndim == 1 else rv[:, 1:]
    overall = rv if rv.ndim == 1 else rv[:, 0]
    auc, _ = cumulative_dynamic_auc(yt, yv, at_horizon, [36., 60.])
    return [concordance_index_censored(yt['event'], yt['time'], rt)[0],
            concordance_index_censored(yv['event'], yv['time'], overall)[0], *auc]


def ct_metrics(arm, cohort):
    rows = []
    for fold in range(5):
        folder = result(arm, fold)
        row = json.loads((folder / 'completed.json').read_text())
        assert row['device'] == 'cuda' and row['fold'] == fold and row['model'] == arm
        if arm in CLASSIC:
            with np.load(folder / 'predictions.npz') as scores:
                rt, rv = scores['train'], scores['val']
        else:
            tr, va = cv_fold_indices(cohort, fold)
            fields = ['risk_score', 'risk_36m', 'risk_60m']
            rt = read_aligned(folder, cohort, tr, 'train')[fields[0]].to_numpy(dtype=np.float32)
            rv = read_aligned(folder, cohort, va, 'val')[fields].to_numpy(dtype=np.float32)
            curve_path = folder / ('selection.csv' if arm == 'PC-Hazard' else 'training_curves.csv')
            curve = pd.read_csv(curve_path)
            best = curve.loc[curve.val_cindex.idxmax()]
            assert row['best_epoch'] == int(best.epoch)
            np.testing.assert_allclose(row['val_cindex'], best.val_cindex, atol=1e-7, rtol=0)
        values = [row[k] for k in METRICS]
        np.testing.assert_allclose(values, measured(cohort, fold, rt, rv), atol=1e-7, rtol=0)
        rows.append(dict(fold=fold, **dict(zip(METRICS, values, strict=True))))
    return pd.DataFrame(rows)


def table(slug, models):
    folds = pd.concat([frame.assign(model=name) for name, frame in models.items()], ignore_index=True)
    folds.to_csv(HERE / f'{slug}_folds.csv', index=False)
    group = folds.groupby('model', sort=False)[METRICS]
    means, sd = group.mean(), group.std(ddof=1)
    means.join(sd.add_suffix('_sd')).to_csv(HERE / f'{slug}_summary.csv')
    cells = means.copy().astype(object)
    for key in METRICS:
        cells[key] = [f'{m:.4f} ± {s:.4f}' for m, s in zip(means[key], sd[key], strict=True)]
    return cells.to_markdown()


def report(cohort):
    for arm in ('DeepSurv', 'KD uniform', 'KD no PAMT', 'Uniform teacher'):
        audit_path(result(arm), cohort)
    ct = archived(result('DeepSurv'))
    teacher, student = archived(TEACHER), archived(STUDENT)
    main = {'Pathology ABMIL': archived(PA), 'CT DeepSurv': ct,
            'Multimodal teacher': teacher, 'CT KD-KL student': student}
    fusion = {name: archived(path) for name, path in FUSION_PATHS.items()}
    ablation = {'CT-only Cox': ct, 'KD uniform CT-token teacher': archived(result('KD uniform')),
                'KD cross-attention teacher, no PAMT': archived(result('KD no PAMT')),
                'KD cross-attention + PAMT teacher': student}
    comparison = {arm: ct_metrics(arm, cohort) for arm in (*CLASSIC, *TABULAR)}
    comparison.update(DeepSurv=ct)
    comparison['3D ResNet-18 + Cox'] = archived(RESNET)
    comparison.update({arm: ct_metrics(arm, cohort) for arm in IMAGE})
    comparison['CT KD-KL student'] = student
    sections = [
        ('Main models', 'main', main), ('Teacher fusion without PAMT', 'fusion', fusion),
        ('Teacher PAMT ablation', 'teacher_ablation', {'Cross-attention': archived(CROSS), 'Cross-attention + PAMT': teacher}),
        ('Student ablation', 'student_ablation', ablation),
        ('CT survival baselines', 'ct_comparison', comparison),
    ]
    lines = ['# Pact v7 第三章对比与消融', '',
             '固定原 Pact v7 五折、721 例，模型按验证 C-index 选轮，以下为内部验证五折均值 ± 样本标准差。'
             '主学生固定为 KD 权重 10、温度 4。学生消融均在 GPU 上运行，新数据训练标准化只用当前训练折。'
             '传统 CUDA 模型固定设置，Elastic-Net Cox l1 ratio 0.5、既有正则路径第 15 点，'
             'RSF 100 树、最小叶 3，GBSA 100 树、学习率 0.1、深度 2。', '']
    for title, slug, models in sections:
        lines.extend([f'## {title}', '', table(slug, models), ''])
    lines.extend(['## 参数量', '',
                  'PC-Hazard 14,729，DeepHitSingle 14,762，DeepSurv 和 CT KD-KL 学生均为 61,313，'
                  '3D DenseNet-121 11,243,649，3D MobileNetV2 2,353,601。'
                  '历史 3D ResNet-18 为 33,117,761 个可训练参数，已按 v7 五折权重的实际结构核验。'
                  '参数量不含上游 Radiomics 提取。', ''])
    (HERE / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print('COMPLETE: v7 thesis comparisons and ablations.', flush=True)
