"""Recompute MSE metrics and summarize teacher transfer diagnostics."""
import json

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

from run import HERE, THESIS, load_inputs

METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def verify_mse(cohort):
    results = []
    for weight in (1, 5, 10):
        folder = HERE / 'results' / f'mse_w{weight}'
        assert json.loads((folder / 'completed.json').read_text()) == {'folds': 5, 'device': 'cuda'}
        stored = pd.read_csv(folder / 'metrics.csv', dtype={'fold': str}).set_index('fold')
        for fold in range(5):
            row = dict(weight=weight, fold=fold)
            targets, risks = {}, {}
            for split, mask in [('train', cohort.split.ne(fold)), ('val', cohort.split.eq(fold))]:
                patients = cohort.loc[mask].set_index('case_id')
                frame = pd.read_csv(folder / f'fold_{fold}/{split}_predictions.csv', dtype={'case_id': str})
                frame = frame.set_index('case_id', verify_integrity=True)
                assert set(frame.index) == set(patients.index)
                patients = patients.loc[frame.index]
                event = frame['dfs.status'].to_numpy(bool)
                time = frame['dfs.month'].to_numpy(np.float32)
                np.testing.assert_array_equal(event, patients.event.to_numpy(bool))
                np.testing.assert_array_equal(time, patients.time.to_numpy(np.float32))
                targets[split], risks[split] = Surv.from_arrays(event, time), frame.risk_score.to_numpy()
                row[f'{split}_cindex'] = concordance_index_censored(event, time, risks[split])[0]
            for month in (36, 60):
                row[f'auc_{month}m'] = cumulative_dynamic_auc(
                    targets['train'], targets['val'], risks['val'], [month])[0][0]
            np.testing.assert_allclose([row[k] for k in METRICS], stored.loc[str(fold), METRICS].astype(float),
                                       atol=1e-9, rtol=0)
            results.append(row)
    return pd.DataFrame(results)


def table(frame):
    return frame.to_markdown(index=False, floatfmt='.4f')


def main():
    cohort, _ = load_inputs()
    assert all(json.loads((HERE / 'target_verification.json').read_text()).values())
    results = verify_mse(cohort)
    results.to_csv(HERE / 'mse_fold_metrics.csv', index=False)
    means = results.groupby('weight')[METRICS].mean()
    old = pd.read_csv(THESIS / '知识蒸馏对比实验/summary.csv').set_index('method')
    reference = old.loc[['no_kd', 'listwise_kl', 'mse'], [k + '_mean' for k in METRICS]]
    reference.columns = METRICS
    reference.index = ['CT 无蒸馏', '旧教师 KL λ10 T8', '旧教师 MSE λ10']
    means.index = [f'Test65 MSE λ{w}' for w in means.index]
    comparison = pd.concat([reference, means]).rename_axis('模型').reset_index()
    comparison.to_csv(HERE / 'mse_summary.csv', index=False)
    kd = pd.concat([pd.read_csv(HERE / f'kd_only_{arm}.csv') for arm in ('old', 'new')])
    assert set(kd.groupby(['fold', 'subset']).size()) == {2}
    assert set(kd.fold) == set(range(5)) and set(kd.subset) == {'fit', 'holdout'}
    heldout = kd[kd.subset.eq('holdout')].pivot(index='fold', columns='teacher', values='spearman')[['old', 'new']]
    heldout.loc['mean'] = heldout.mean()
    pairs = pd.read_csv(HERE / 'pair_metrics.csv')
    pairs = pairs[pairs.split.eq('val')].groupby(['model', 'group']).cindex.mean().unstack()[['overall', 'EE', 'EC']]
    gradients = pd.read_csv(HERE / 'gradient_metrics.csv').drop(columns=['fold', 'batches']).groupby('teacher').mean()
    risks = pd.read_csv(HERE / 'risk_distribution.csv')
    risks = risks[risks.split.eq('train') & risks.model.isin(['old_teacher', 'new_teacher'])]
    scales = risks.groupby('model')[['sd', 'normalized_entropy_t8']].mean()
    (HERE / 'report.md').write_text(f"""# Test65 教师蒸馏诊断

本地论文教师的五折训练风险与原 Test65 `k4_w0.1`、18 组 KL 搜索的哈希清单完全一致。
检查了两套教师的 DFS 时间、事件、训练病例及 Radiomics 输入。
此前 GitHub 的论文教师结果目录仍显示历史 Top2、权重 10 配置，18 组搜索实际使用 Test65。

## MSE 学生

{table(comparison)}

使用既有 GPU 训练器和原 v8 五折，各组 5 折、合计 15 次训练。按原协议用外层验证 C-index 选轮。
MSE 直接作用于原始风险分数，教师之间的尺度差异也会改变 MSE 的实际监督强度。所有 MSE 折指标均用逐病例预测复算。

## 风险分布及 EE/EC

{table(scales.reset_index())}

熵使用固定种子按 32 人随机分批和 Breslow 事件风险集计算，按风险集最大熵归一化，
均值按折计算，去掉只有一个患者的风险集。

{table(pairs.reset_index())}

EE 为双方都发生事件，EC 为事件患者与删失患者。仍按患者原所在验证折生成可比较患者对。

## Cox 和加权 KL 的参数梯度

{table(gradients.reset_index())}

在 λ10、T8 的已保存学生 checkpoint 上使用相同的折内重放批次与 eval 模式计算梯度。
这反映选中 checkpoint 的局部梯度关系，训练过程各轮的梯度关系仍待验证。

## KD-only 风险可复现性

{table(heldout.rename_axis('fold').reset_index())}

各外层训练折内部按事件分层划分 80% 拟合、20% 诊断留出。两位教师共用划分、种子和超参数，
学生仅优化 KL（λ10，T8），预先固定 30 轮。在诊断留出集评估学生和教师风险的 Spearman。
教师曾用这些折内患者拟合，因此该结果评价 CT 学生能否复现教师的既有风险，
教师在新患者上的泛化表现由外层验证指标衡量。每组仍只有一个随机种子。
""")
    print(f'Verified {len(results)} MSE folds from {2 * len(results)} predictions files, '
          f'{len(kd)//2} KD-only fold runs and five target hashes')
    print(table(comparison))
    print(table(heldout.rename_axis('fold').reset_index()))


if __name__ == '__main__':
    main()
