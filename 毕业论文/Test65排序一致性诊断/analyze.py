"""Compare teacher and student rankings within each saved v8 validation fold."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sksurv.metrics import concordance_index_censored

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
PATHS = {
    '旧教师': 'GPU统一重训/历史教师_PAMT_Top2_w10/结果',
    'Test65': '03_病理CT教师/结果',
    'CT 基线': '02_单模态CT/结果',
    '旧 KL': '04_CT学生_KL/结果',
    '旧 MSE': '知识蒸馏对比实验/results/mse',
    'Test65 KL 原始': 'Test65学生参数搜索/results/w10_t8',
    'Test65 KL 搜索第一': 'Test65学生参数搜索/results/w0.5_t2',
    'Test65 MSE 原始': 'Test65蒸馏诊断/results/mse_w10',
    'Test65 KL 尺度匹配': 'Test65风险尺度匹配/results/kl',
    'Test65 MSE 尺度匹配': 'Test65风险尺度匹配/results/mse',
    'Test65 CT 特征': 'Test65特征蒸馏/results',
}
COMPARISONS = {
    '旧教师': ['CT 基线', '旧 KL', '旧 MSE'],
    'Test65': ['CT 基线', *[name for name in PATHS if name.startswith('Test65 ')]],
}
TOL = 1e-8


def load(name, fold):
    path = THESIS / PATHS[name] / f'fold_{fold}/val_predictions.csv'
    frame = pd.read_csv(path, dtype={'case_id': str}).set_index('case_id', verify_integrity=True)
    assert frame.index.notna().all() and np.isfinite(frame.risk_score).all()
    return frame


def directions(risk, first, second):
    diff = risk[first] - risk[second]
    return np.where(np.abs(diff) <= TOL, 0, np.sign(diff))


def main():
    pairs, folds, newly_correct, seen = [], [], [], set()
    for fold in range(5):
        ct = load('CT 基线', fold)
        assert not seen.intersection(ct.index)
        seen.update(ct.index)
        time = ct['dfs.month'].to_numpy(np.float32)
        event = ct['dfs.status'].to_numpy(bool)
        # Match Harrell comparability, including a tied-time event versus censoring.
        i, j = np.where(event[:, None] & ((time[:, None] < time) | ((time[:, None] == time) & ~event)))
        groups = {'Overall': np.ones(len(i), dtype=bool), 'EE': event[j], 'EC': ~event[j]}
        risks, signs = {}, {}
        for name in PATHS:
            frame = load(name, fold)
            assert set(frame.index) == set(ct.index)
            frame = frame.loc[ct.index]
            np.testing.assert_array_equal(frame['dfs.month'].to_numpy(np.float32), time)
            np.testing.assert_array_equal(frame['dfs.status'].to_numpy(bool), event)
            risks[name] = frame.risk_score.to_numpy()
            signs[name] = directions(risks[name], i, j)
            expected = concordance_index_censored(event, time, risks[name], tied_tol=TOL)[0]
            np.testing.assert_allclose((signs[name].mean() + 1) / 2, expected, atol=1e-12)
        for teacher, students in COMPARISONS.items():
            for student in students:
                folds.append(dict(fold=fold, teacher=teacher, student=student,
                                  spearman=spearmanr(risks[teacher], risks[student]).statistic))
                for group, mask in groups.items():
                    t, s, b = (signs[n][mask] for n in (teacher, student, 'CT 基线'))
                    agreement = (t * s > 0)
                    helpful = (t > 0) & (b < 0)
                    harmful = (t < 0) & (b > 0)
                    pairs.append(dict(fold=fold, teacher=teacher, student=student, group=group,
                                      pairs=len(s), agreement=agreement.mean(),
                                      either_tied=np.count_nonzero((t == 0) | (s == 0)),
                                      teacher_cindex=(t.mean() + 1) / 2, student_cindex=(s.mean() + 1) / 2,
                                      teacher_right_ct_wrong=int(helpful.sum()),
                                      student_correct_on_those=int(np.count_nonzero(helpful & (s > 0))),
                                      teacher_wrong_ct_right=int(harmful.sum()),
                                      student_wrong_on_those=int(np.count_nonzero(harmful & (s < 0)))))
        new_only = (signs['Test65'] > 0) & (signs['旧教师'] < 0) & (signs['CT 基线'] < 0)
        for group, mask in groups.items():
            selected = new_only & mask
            for student in ('旧 KL', '旧 MSE', *COMPARISONS['Test65'][1:]):
                newly_correct.append(dict(fold=fold, group=group, student=student,
                                          pairs=int(selected.sum()),
                                          student_correct=int(np.count_nonzero(selected & (signs[student] > 0)))))
    assert len(seen) == 721
    fold_stats = pd.DataFrame(folds)
    stats = pd.DataFrame(pairs)
    assert len(stats) == 3 * len(fold_stats) and np.isfinite(fold_stats.spearman).all()
    stats.to_csv(HERE / 'fold_pair_metrics.csv', index=False)
    fold_stats.to_csv(HERE / 'fold_spearman.csv', index=False)
    keys = ['teacher', 'student']
    mean = stats.groupby([*keys, 'group'], sort=False)[['agreement', 'teacher_cindex', 'student_cindex']].mean().unstack('group')
    mean.columns = [f'{metric}_{group}' for metric, group in mean.columns]
    mean['spearman'] = fold_stats.groupby(keys, sort=False).spearman.mean()
    mean = mean.reset_index()
    mean.to_csv(HERE / 'summary.csv', index=False)
    counts = ['pairs', 'either_tied', 'teacher_right_ct_wrong', 'student_correct_on_those',
              'teacher_wrong_ct_right', 'student_wrong_on_those']
    totals = stats.groupby([*keys, 'group'], sort=False)[counts].sum().reset_index()
    totals.to_csv(HERE / 'pair_counts.csv', index=False)
    new_counts = pd.DataFrame(newly_correct)
    new_counts.to_csv(HERE / 'test65_only_correct_by_fold.csv', index=False)
    new_summary = new_counts.groupby(['group', 'student'], sort=False)[['pairs', 'student_correct']].sum()
    new_summary['fraction_correct'] = new_summary.student_correct / new_summary.pairs
    new_summary = new_summary.reset_index()
    columns = [*keys, 'spearman', 'agreement_EE', 'agreement_EC',
               'student_cindex_Overall', 'student_cindex_EE', 'student_cindex_EC']
    (HERE / 'report.md').write_text(
        '# 外层验证集教师–学生排序一致性\n\n'
        '仅使用既有 v8 五折验证预测。按患者 ID、DFS 时间和事件匹配，逐折构造 Harrell 可比较对。'
        'EE 指两人均发生事件，EC 指事件患者与删失患者。'
        '一致率以该类全部可比较对为分母，平分按不一致计。'
        'C-index 对风险平分计半分。风险差绝对值不超过 1e-8 视为平分。'
        '下表为五折等权平均，患者对计数按折加总。\n\n'
        + mean[columns].to_markdown(index=False, floatfmt='.4f') + '\n\n'
        '## 教师与 CT 基线持相反方向的患者对\n\n'
        + totals.loc[totals.student.isin(['旧 KL', '旧 MSE', 'Test65 KL 尺度匹配', 'Test65 MSE 尺度匹配']),
                     [*keys, 'group', *counts[2:]]].to_markdown(index=False) + '\n\n'
        '## Test65 教师独有的纠错\n\n'
        '仅纳入 Test65 教师排对、旧教师和单模态 CT 都排错的患者对。\n\n'
        + new_summary.to_markdown(index=False, floatfmt='.4f') + '\n\n'
        'Spearman、排序一致率和真实结局一致率回答不同问题。'
        '患者对共享患者，计数用于描述，不能把患者对视为独立样本。\n')
    print(mean[columns].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(totals.loc[totals.student.isin(['旧 KL', 'Test65 KL 尺度匹配', 'Test65 MSE 尺度匹配'])].to_string(index=False))


if __name__ == '__main__':
    main()
