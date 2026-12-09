"""Four-quadrant ranking diagnostic using existing, aligned outer predictions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'Test65排序一致性诊断'))
from analyze import THESIS, PATHS, TOL

MODELS = {
    'CT': 'CT 基线', 'Teacher': 'Test65', 'KL raw': 'Test65 KL 原始',
    'KL matched': 'Test65 KL 尺度匹配', 'MSE raw': 'Test65 MSE 原始',
    'MSE matched': 'Test65 MSE 尺度匹配', 'Feature KD': 'Test65 CT 特征',
}
QUADRANTS = ('A', 'B', 'C', 'D')


def comparable(time, event):
    return np.where(event[:, None] & ((time[:, None] < time) | ((time[:, None] == time) & ~event)))


def predictions(folder, fold, split):
    return pd.read_csv(folder / f'fold_{fold}/{split}_predictions.csv', dtype={'case_id': str}) \
        .set_index('case_id', verify_integrity=True)


def aligned(folders, fold):
    ct = predictions(folders['CT'], fold, 'val')
    train = predictions(folders['CT'], fold, 'train')
    time, event = ct['dfs.month'].to_numpy(np.float32), ct['dfs.status'].to_numpy(bool)
    assert set(train.index).isdisjoint(ct.index) and len(train) + len(ct) == 721
    ids, risks, scale = set(ct.index), {}, {}
    for name, folder in folders.items():
        val = predictions(folder, fold, 'val')
        ref = predictions(folder, fold, 'train')
        assert set(val.index) == ids and set(ref.index) == set(train.index)
        val, ref = val.loc[ct.index], ref.loc[train.index]
        for key in ('dfs.month', 'dfs.status'):
            np.testing.assert_array_equal(val[key].to_numpy(np.float32), ct[key].to_numpy(np.float32))
            np.testing.assert_array_equal(ref[key].to_numpy(np.float32), train[key].to_numpy(np.float32))
        risks[name] = val.risk_score.to_numpy()
        scale[name] = ref.risk_score.to_numpy().std()
        assert np.isfinite(risks[name]).all() and np.isfinite(scale[name]) and scale[name] > 0
    return risks, scale, time, event


def analyze(folders, output, n_boot=2000):
    rng = np.random.default_rng(123)
    models = list(folders)
    reference = models.index('KL matched')
    bootstrap_num = np.zeros((n_boot, len(QUADRANTS), len(models)))
    bootstrap_den = np.zeros((n_boot, len(QUADRANTS)))
    rows, margins, records = [], [], []
    margin_cut = .5
    for fold in range(5):
        risks, scale, time, event = aligned(folders, fold)
        i, j = comparable(time, event)
        differences = {name: risk[i] - risk[j] for name, risk in risks.items()}
        signs = {name: np.where(np.abs(diff) <= TOL, 0, np.sign(diff)) for name, diff in differences.items()}
        ct, teacher = signs['CT'], signs['Teacher']
        masks = [(teacher > 0) & (ct > 0), (teacher > 0) & (ct < 0),
                 (teacher < 0) & (ct > 0), (teacher < 0) & (ct < 0)]
        records.append(dict(fold=fold, patients=len(time), pairs=len(i), tied_baselines=int((~np.logical_or.reduce(masks)).sum())))
        scores = np.stack([(signs[name] > 0).astype(float) for name in models], axis=1)
        subgroup = {'Overall': np.ones(len(i), dtype=bool), 'EE': event[j], 'EC': ~event[j]}
        weights = rng.multinomial(len(time), np.full(len(time), 1 / len(time)), size=n_boot)
        for index, (label, mask) in enumerate(zip(QUADRANTS, masks)):
            w = weights[:, i[mask]] * weights[:, j[mask]]
            bootstrap_num[:, index] += w @ scores[mask]
            bootstrap_den[:, index] += w.sum(axis=1)
            for group, subset in subgroup.items():
                selected = mask & subset
                for m, name in enumerate(models):
                    rows.append(dict(fold=fold, group=group, quadrant=label, model=name,
                                     pairs=int(selected.sum()), correct=int(scores[selected, m].sum()),
                                     tied=int(np.count_nonzero(signs[name][selected] == 0))))
        b = masks[1]
        teacher_z = differences['Teacher'] / scale['Teacher']
        for group, subset in subgroup.items():
            for band, band_mask in [('all', b), ('<0.5 SD', b & (teacher_z < margin_cut)),
                                    ('>=0.5 SD', b & (teacher_z >= margin_cut))]:
                selected = subset & band_mask
                for m, name in enumerate(models):
                    standardized = differences[name][selected] / scale[name]
                    for rank, keep in [('all', np.ones(len(standardized), dtype=bool)),
                                       ('correct', scores[selected, m] > 0),
                                       ('not_correct', scores[selected, m] == 0)]:
                        for value in standardized[keep]:
                            margins.append((group, band, name, rank, value))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'quadrants_by_fold.csv', index=False)
    totals = frame.groupby(['group', 'quadrant', 'model'], sort=False)[['pairs', 'correct', 'tied']].sum()
    totals['rate'] = totals.correct / totals.pairs
    totals.to_csv(output / 'quadrants_summary.csv')
    rates = bootstrap_num / bootstrap_den[:, :, None]
    intervals = []
    for q, label in enumerate(QUADRANTS):
        for k, name in enumerate(models):
            lower, upper = np.quantile(rates[:, q, k], [.025, .975])
            dl, du = np.quantile(rates[:, q, k] - rates[:, q, reference], [.025, .975])
            intervals.append((label, name, lower, upper, dl, du))
    ci = pd.DataFrame(intervals, columns=['quadrant', 'model', 'lo95', 'hi95', 'delta_vs_KL_matched_lo95', 'delta_vs_KL_matched_hi95'])
    ci.to_csv(output / 'bootstrap.csv', index=False)
    mf = pd.DataFrame(margins, columns=['group', 'teacher_margin_band', 'model', 'student_sorting', 'margin'])
    summary = mf.groupby(list(mf.columns[:-1]), sort=False).margin.agg(
        patients_pairs='size', q25=lambda s: s.quantile(.25), median='median', q75=lambda s: s.quantile(.75))
    summary.to_csv(output / 'B_margin_summary.csv')
    audit = pd.DataFrame(records)
    assert audit.patients.sum() == 721
    audit.to_csv(output / 'audit.csv', index=False)
    overall = totals.loc['Overall'].reset_index().merge(ci, on=['quadrant', 'model'])
    subset = overall[~overall.model.isin(['Teacher', 'CT'])]
    b_summary = summary.loc[('Overall', slice(None), slice(None), 'all'), :].reset_index()
    (output / 'report.md').write_text(
        '# 教师与 CT 的增量排序诊断\n\n'
        'A 为双方正确，B 为仅教师正确，C 为仅 CT 正确，D 为双方错误。'
        '两位基准模型任一风险并列的对单列于审核文件。'
        '组内正确率按可比较对计数汇总。95% 区间由 2,000 次逐折患者级配对 Bootstrap 获得。'
        '各模型共用每次重采样，患者对按两人的入样次数乘积加权。'
        '这是固定模型的描述性区间，未计入训练和选模波动。\n\n'
        + subset.to_markdown(index=False, floatfmt='.4f') + '\n\n'
        '## B 组风险差距\n\n'
        '各模型风险差除以各自训练折风险标准差。0.5 SD 是描述性分层阈值。\n\n'
        + b_summary.to_markdown(index=False, floatfmt='.4f') + '\n')
    print(subset[['quadrant', 'model', 'pairs', 'rate', 'lo95', 'hi95']].round(4).to_string(index=False))
    print(b_summary.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairwise', action='store_true')
    args = parser.parse_args()
    folders = {name: THESIS / PATHS[path] for name, path in MODELS.items()}
    if args.pairwise:
        folders['Pairwise KD'] = HERE / 'results'
    analyze(folders, HERE)


if __name__ == '__main__':
    main()
