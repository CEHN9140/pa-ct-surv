"""Render the teacher model results and historical fold audit together."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']


def main():
    folds = pd.read_csv(HERE / 'fold_metrics.csv')
    if any(sorted(group.fold.tolist()) != list(range(5)) for _, group in folds.groupby('arm')):
        raise ValueError('Incomplete teacher results')
    grouped = folds.groupby('arm', sort=False)[METRICS]
    mean, sd = grouped.mean(), grouped.std(ddof=1)
    table = pd.DataFrame({key: [f'{m:.4f} ± {s:.4f}' for m, s in zip(mean[key], sd[key], strict=True)]
                          for key in METRICS}, index=mean.index)
    pairs = pd.read_csv(HERE / 'paired.csv')
    prior = pd.read_csv(HERE / 'historical_paired.csv')
    prior = prior[['level', 'contrast', 'metric', 'mean_delta', 'wins']]
    gate = folds.loc[folds.arm.eq('Gated'), 'gate']
    (HERE / 'report.md').write_text(
        '# 教师门控残差与逐折核查\n\n'
        'B 为均匀聚合，C 为 Cross-Attention，D 为 Cross-Attention + PAMT。'
        'Gated 以均匀读出为基底并加入可训练注意力残差，使用 Cox 损失。'
        '本轮四组使用相同 v8 外层五折与训练折内 FIT/STOP 选轮，'
        '均值 ± 样本标准差如下。\n\n'
        + table.to_markdown() + '\n\n'
        + f'门控初值为 0.20。五折输出门控均值为 {gate.mean():.4f}，范围为 {gate.min():.4f}–{gate.max():.4f}。'
        '该标量为插值系数。其大小无法单独说明注意力所学信息的预后价值。\n\n'
        '## 同折门控教师减去已有结构\n\n'
        + pairs.to_markdown(index=False, floatfmt='.4f') + '\n\n'
        '## 历史 Test58 教师和对应学生的逐折核查\n\n'
        '历史教师和学生按外层验证 C-index 选轮，相应差值单列。'
        'wins 为差值为正的折数。逐折数值见 [历史配对表](historical_paired.csv)。\n\n'
        + prior.to_markdown(index=False, floatfmt='.4f') + '\n', encoding='utf-8'
    )


if __name__ == '__main__':
    main()
