"""Assemble the frozen v8 thesis ablations from their five-fold sources."""
from pathlib import Path
import io
import subprocess

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
ROOT = THESIS.parent
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m', 'val_EE']
TEST58 = ROOT / 'tests/58_teacher_information_path'
V2 = THESIS / '第三章对比实验/Comparison_V2'
KD_ARCHIVE = 'f4f6958:毕业论文/知识蒸馏对比实验/fold_metrics.csv'


def ee_predictions(directory, fold):
    predictions = pd.read_csv(directory / f'fold_{fold}/val_predictions.csv', dtype={'case_id': str})
    cohort = pd.read_csv(ROOT / 'data/pact_v8/eagle_top25/all_label_roi64.csv', dtype={'ct_id': str})
    expected = cohort.loc[cohort.split.eq(fold)].set_index('ct_id', verify_integrity=True)
    predictions = predictions.set_index('case_id', verify_integrity=True)
    if set(predictions.index) != set(expected.index):
        raise ValueError(f'Validation patient mismatch in {directory}, fold {fold}')
    aligned = expected.loc[predictions.index]
    np.testing.assert_array_equal(aligned.event, predictions['dfs.status'])
    np.testing.assert_array_equal(aligned.time.astype('float32'), predictions['dfs.month'].astype('float32'))
    events = predictions.loc[predictions['dfs.status'].eq(1)]
    return concordance_index_censored(
        np.ones(len(events), dtype=bool), events['dfs.month'].to_numpy(), events.risk_score.to_numpy()
    )[0]


def row_source(table, group, source, prediction_dir=None):
    rows = table.loc[table.fold.astype(str).isin(list('01234'))].copy()
    rows['fold'] = rows.fold.astype(int)
    if sorted(rows.fold.tolist()) != list(range(5)):
        raise ValueError(f'{group} must contain one record for each fold')
    if prediction_dir is not None:
        rows['val_EE'] = [ee_predictions(prediction_dir, fold) for fold in rows.fold]
    rows['group'] = group
    rows['source'] = source
    return rows.reindex(columns=['group', 'fold', 'source', *METRICS])


def mean_table(frame):
    grouped = frame.groupby('group', sort=False)[METRICS]
    counts = grouped.count()
    means = grouped.mean()
    spread = grouped.std(ddof=1)
    return pd.DataFrame({
        key: [f'{avg:.4f} ± {sd:.4f}' if n == 5 else '—'
              for avg, sd, n in zip(means[key], spread[key], counts[key], strict=True)]
        for key in METRICS
    }, index=means.index)


def main():
    fusion = pd.read_csv(V2 / '02_融合策略对比/fold_metrics.csv')
    test58 = pd.read_csv(TEST58 / 'fold_metrics.csv').rename(columns={'val_EE_cindex': 'val_EE'})
    archived_kd = pd.read_csv(io.StringIO(subprocess.check_output(
        ['git', 'show', KD_ARCHIVE], cwd=ROOT, text=True
    )))
    teacher = [
        row_source(fusion[fusion.model.eq('Feature Concatenation')], 'T1', 'Comparison V2 direct concatenation'),
        row_source(test58[test58.variant.eq('C')], 'T2', 'Test58-C'),
        row_source(test58[test58.variant.eq('D')], 'T3', 'Test58-D / archived teacher'),
    ]
    students = [
        row_source(archived_kd[archived_kd.method.eq('no_kd')], 'S1', 'f4f6958 no_kd',
                   THESIS / '02_单模态CT/结果'),
        row_source(archived_kd[archived_kd.method.eq('mse')], 'S2', 'f4f6958 mse'),
    ]
    s3 = HERE / 'S3/结果'
    s3_ready = (s3 / 'completed.json').exists()
    if s3_ready:
        students.append(row_source(pd.read_csv(s3 / 'metrics.csv'), 'S3', 'Test58-C + Listwise KL', s3))
    students.append(row_source(archived_kd[archived_kd.method.eq('listwise_kl')], 'S4', 'f4f6958 listwise_kl',
                               THESIS / '04_CT学生_KL/结果'))
    main_rows = pd.concat([*teacher, *students], ignore_index=True)
    main_rows.to_csv(HERE / 'fold_metrics.csv', index=False)
    grouped = main_rows.groupby('group', sort=False)[METRICS]
    grouped.mean().add_suffix('_mean').join(grouped.std(ddof=1).add_suffix('_sd')).to_csv(HERE / 'summary.csv')

    extra = pd.concat([
        row_source(test58[test58.variant.eq('B')], 'Test58-B（均匀读出，保留 Value 和输出投影）', 'Test58-B'),
        row_source(fusion[fusion.model.eq('Cross-Attention')], 'V2 Cross-Attention（无 PAMT）', 'Comparison V2'),
    ])
    by_fold = pd.concat([main_rows, extra]).pivot(index='fold', columns='group', values='val_cindex')
    pairs = [('T3', 'T2'), ('S4', 'S1'), ('S4', 'S2')]
    if s3_ready:
        pairs.append(('S4', 'S3'))
    comparisons = pd.DataFrame({
        f'{a} − {b}': by_fold[a] - by_fold[b] for a, b in pairs
    }).T
    comparisons['平均差'] = comparisons.mean(axis=1)
    comparisons['提高折数'] = (comparisons.iloc[:, :5] > 0).sum(axis=1)
    comparisons.to_csv(HERE / 'paired_val_cindex.csv')

    state = 'S3 五折已完成。' if s3_ready else 'S3 五折结果待汇总。'
    (HERE / 'report.md').write_text(
        '# 第三章消融实验\n\n'
        '采用原 pact_v8 五折。表内为五折均值 ± 样本标准差。模型按验证 C-index 选轮。\n\n'
        '## 教师消融\n\n'
        'T1 将七类 CT Token 直接平均后与病理表征拼接，来自 Comparison V2。'
        'T2 和 T3 分别用 Test58-C 和 D，以保持去掉 PAMT 的比较与论文归档教师匹配。'
        'T1 与 T2 涉及两批训练实现。Cross-Attention 的同批比较可用下方 V2 两组，'
        '也可用训练流程匹配的 Test58-B 与 T2。\n\n'
        + mean_table(pd.concat(teacher)).to_markdown()
        + '\n\n'
        + mean_table(extra).to_markdown()
        + '\n\n## 学生消融\n\n'
        'S1 为 Cox，S2 为完整教师加 MSE，S3 为无 PAMT 教师加风险集 KL，S4 为完整教师加风险集 KL。'
        '两组风险集 KL 设定为温度 8、权重 10。MSE 与 KL 量纲不同，相同系数对应本轮固定比较条件。'
        'S2 的历史逐折表未记录 EE，表格以破折号表示。'
        + state + '\n\n'
        + mean_table(pd.concat(students)).to_markdown()
        + '\n\n## 逐折 Val C-index 差值\n\n'
        + comparisons.to_markdown(floatfmt='.4f')
        + '\n', encoding='utf-8'
    )


if __name__ == '__main__':
    main()
