"""Audit and consolidate archived and newly refitted v8 baselines."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

# The original expansion imports its own run.py by name. Take the driver from
# the launched entry point so report generation uses the new experiment.
from __main__ import ARMS, COMPARISON, HERE, METRICS, THESIS, partition, previous, roles_info

FIXED = ('Elastic-Net Cox', 'GBSA')
NAMES = {'Cox': 'DeepSurv-style Cox-only', 'KD-KL': 'KD-KL（本文）', 'RSF': 'RSF（折内调参）'}


def audit_new(folder, row, cohort):
    _, _, train, val = partition(cohort, row['fold'])
    predictions, outcomes = [], []
    for split, indices in [('train', train), ('val', val)]:
        expected = cohort.iloc[indices]
        frame = pd.read_csv(folder / f'{split}_predictions.csv', dtype={'ct_id': str})
        np.testing.assert_array_equal(frame.ct_id, expected.ct_id)
        np.testing.assert_array_equal(frame.event, expected.event)
        np.testing.assert_array_equal(frame.time.astype('float32'), expected.time.astype('float32'))
        predictions.append(frame[['risk_score', 'risk_36m', 'risk_60m']])
        outcomes.append(Surv.from_arrays(frame.event.to_numpy(bool), frame.time.to_numpy(np.float32)))
    values = [concordance_index_censored(y['event'], y['time'], risk.risk_score)[0]
              for y, risk in zip(outcomes, predictions, strict=True)]
    values.extend(cumulative_dynamic_auc(*outcomes, predictions[1].iloc[:, 1:].to_numpy(), [36., 60.])[0])
    np.testing.assert_allclose(values, [row[k] for k in METRICS], atol=1e-8, rtol=0)
    np.testing.assert_allclose(row['weight_mb'], (folder / 'weights.pt').stat().st_size / 1e6)


def audit_rsf(cohort, features, base, row):
    fold = int(row.fold)
    _, _, tr, val = partition(cohort, fold)
    data = features.to_numpy()
    scaler = StandardScaler().fit(data[tr])
    model = RandomSurvivalForest(min_samples_leaf=int(row.min_samples_leaf), random_state=123)
    model.fit(scaler.transform(data[tr]), Surv.from_arrays(
        cohort.event.iloc[tr].to_numpy(bool), cohort.time.iloc[tr].to_numpy(np.float32)
    ))
    original = pd.read_csv(base / f'runs/RSF/fold_{fold}/val_predictions.csv', dtype={'case_id': str})
    np.testing.assert_array_equal(original.case_id, cohort.case_id.iloc[val])
    np.testing.assert_allclose(model.predict(scaler.transform(data[val])), original.risk, atol=1e-10, rtol=0)
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'rsf.joblib'
        joblib.dump((scaler, model), path)
        size = path.stat().st_size / 1e6
    return sum(tree.tree_.node_count for tree in model.estimators_), size


def summarize():
    cohort, features, _ = previous.v1.inputs()
    base = THESIS / '学生统一协议验证'
    student = pd.read_csv(base / 'fold_metrics.csv').rename(columns={'arm': 'model', 'parameters': 'complexity_count'})
    student['complexity_unit'] = 'parameters'
    student.loc[student.model.eq('RSF'), 'complexity_unit'] = 'nodes'
    for index, row in student.loc[~student.model.eq('RSF')].iterrows():
        folder = base / 'runs' / row.model / f'fold_{row.fold}'
        student.loc[index, 'weight_mb'] = (folder / 'best_model.pth').stat().st_size / 1e6
        student.loc[index, 'package_mb'] = sum((folder / name).stat().st_size
                                               for name in ['best_model.pth', 'preprocessor.joblib']) / 1e6
    for index, row in student.loc[student.model.eq('RSF')].iterrows():
        nodes, size = audit_rsf(cohort, features, base, row)
        student.loc[index, ['complexity_count', 'package_mb']] = [nodes, size]
    student['model'] = student.model.map(NAMES)

    pc = pd.read_csv(THESIS / 'CT补充对比/fold_metrics.csv').query("arm == 'PC-Hazard'").copy()
    pc = pc.rename(columns={'arm': 'model', 'parameters': 'complexity_count'})
    pc['complexity_unit'] = 'parameters'
    fixed = pd.read_csv(COMPARISON / '官方默认配置/fold_metrics.csv')
    fixed = fixed[fixed.model.isin(FIXED)].rename(columns={'count': 'complexity_count', 'unit': 'complexity_unit'})

    fresh = []
    for arm in ARMS:
        for fold in range(5):
            folder = HERE / 'runs' / arm / f'fold_{fold}'
            row = json.loads((folder / 'completed.json').read_text())
            if row['roles'] != roles_info(cohort, fold):
                raise ValueError(f'Unexpected fold partition for {arm} fold {fold}')
            audit_new(folder, row, cohort)
            fresh.append(row)

    columns = ['model', 'fold', 'input', 'selection', 'device', *METRICS, 'complexity_unit',
               'complexity_count', 'weight_mb', 'package_mb']
    result = pd.concat([fixed.assign(selection='固定参数'), student.assign(selection='训练折内选择'),
                        pc.assign(selection='训练折内选择'), pd.DataFrame(fresh).assign(selection='训练折内选择')],
                       ignore_index=True)
    result['input'] = np.where(result.model.isin(previous.IMAGE), '三维 CT ROI', 'Radiomics')
    result['model'] = result.model.replace({'DeepHit': 'DeepHitSingle'})
    order = (*FIXED, NAMES['RSF'], NAMES['Cox'], 'PC-Hazard', 'DeepHitSingle', *previous.IMAGE, NAMES['KD-KL'])
    if set(result.model) != set(order) or any(sorted(g.fold.tolist()) != list(range(5))
                                             for _, g in result.groupby('model')):
        raise ValueError('Expected ten complete v8 five-fold rows')
    result['model'] = pd.Categorical(result.model, categories=order, ordered=True)
    result = result.sort_values(['model', 'fold'])
    result[columns].to_csv(HERE / 'fold_metrics.csv', index=False)
    grouped = result.groupby(['model', 'input', 'selection'], observed=True, sort=False)
    mean_cols = [*METRICS, 'complexity_count', 'weight_mb', 'package_mb']
    mean, sd = grouped[mean_cols].mean(), grouped[METRICS].std(ddof=1)
    merged = mean.join(sd.add_suffix('_sd')).join(grouped.complexity_unit.first())
    merged.reset_index().to_csv(HERE / 'summary.csv', index=False)
    table = mean[METRICS].copy()
    for metric in METRICS:
        table[metric] = [f'{x:.4f} ± {s:.4f}' for x, s in zip(mean[metric], sd[metric], strict=True)]
    paired = []
    fold_scores = result.pivot(index='fold', columns='model', values=METRICS)
    for model in order[:-1]:
        for metric in METRICS[1:]:
            delta = fold_scores[metric][NAMES['KD-KL']] - fold_scores[metric][model]
            paired.append(dict(model=model, metric=metric,
                               **{f'fold_{fold}': value for fold, value in delta.items()},
                               mean_delta=delta.mean(), sd_delta=delta.std(ddof=1), wins=int(delta.gt(0).sum())))
    pd.DataFrame(paired).to_csv(HERE / 'paired_differences.csv', index=False)
    out = HERE / 'report.md'
    out.write_text(
        '# CT 学生正文对比\n\n'
        '正文包含 9 个基线及本文 KD-KL。统一采用 v8 外层五折。'
        '两种固定参数的传统模型直接在外层训练折拟合，其余模型在训练折内选择并在完整训练折重拟合。'
        'Radiomics 路线使用 413 维特征，三维路线使用 64³ ROI。'
        '报告五折均值 ± 样本标准差。'
        '三维 ResNet-18 沿用公开 MedicalNet 权重，DenseNet-121 和 MobileNetV2 随机初始化。'
        'DeepHitSingle 和 PC-Hazard 使用 1–60 月平均累计事件概率计算 C-index，'
        '并各取 36 月、60 月累计事件概率计算相应 IPCW AUC。\n\n'
        + table.reset_index().to_markdown(index=False)
        + '\n\n## 模型复杂度与存储\n\n'
        '神经网络按参数量统计。传统模型按非零系数或节点计数。'
        'RSF 推理包大小以复现归档验证风险的同配置重拟合估算。缺项表示该产物未单独测量。\n\n'
        + merged[['complexity_unit', *mean_cols[4:]]].reset_index()
        .replace({np.nan: None}).to_markdown(index=False, floatfmt='.4f', missingval='—')
        + '\n\n[逐折结果](fold_metrics.csv) · [完整汇总](summary.csv) · [KD-KL 逐折差值](paired_differences.csv)\n',
        encoding='utf-8',
    )
    print('Verified four new model prediction sets on five folds each and assembled 50 records.')
