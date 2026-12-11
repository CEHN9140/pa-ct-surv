"""Summarize nested CT comparisons and label the two archived protocols."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
METRICS = ['train_cindex', 'val_cindex', 'auc_36m', 'auc_60m']
COLUMNS = ['model', 'protocol', 'fold', *METRICS, 'complexity', 'package_mb']


def report():
    current = pd.read_csv(HERE / 'fold_metrics.csv').rename(columns={'arm': 'model', 'parameters': 'complexity'})
    current['protocol'] = '内层选轮'
    original = THESIS / '第三章对比实验/Comparison_V2/03_CT生存模型对比/官方默认配置'
    classic = pd.read_csv(original / 'fold_metrics.csv')
    classic = classic[classic.model.isin(['Elastic-Net Cox', 'RSF'])].rename(columns={'count': 'complexity'})
    classic['protocol'] = '固定默认配置'
    archived = pd.read_csv(original.parent / '扩展对比/fold_metrics.csv')
    student = archived.loc[archived.group.eq('轻量深度 Radiomics') & archived.model.str.contains('Student')].copy()
    student = student.rename(columns={'complexity_count': 'complexity'})
    student['protocol'] = '历史外层选轮'
    all_folds = pd.concat([current[COLUMNS], classic[COLUMNS], student[COLUMNS]], ignore_index=True)
    if any(sorted(group.fold.tolist()) != list(range(5)) for _, group in all_folds.groupby('model')):
        raise ValueError('Each comparison must contain five unique original v8 folds')
    all_folds.to_csv(HERE / 'comparison_folds.csv', index=False)
    groups = all_folds.groupby(['model', 'protocol'], sort=False)
    mean = groups[METRICS + ['complexity', 'package_mb']].mean()
    sd = groups[METRICS].std(ddof=1)
    table = mean.copy()
    for metric in METRICS:
        table[metric] = [f'{a:.4f} ± {b:.4f}' for a, b in zip(mean[metric], sd[metric], strict=True)]
    nnet = pd.read_csv(HERE / 'nnet_audit.csv')
    (HERE / 'report.md').write_text(
        '# CT 补充对比结果\n\n'
        '同一 v8 外层五折。七个新增条件统一采用折内 FIT/STOP 选轮和从头重拟合。'
        '固定默认传统模型直接在完整外层训练折拟合。原 KD-KL 学生为不同选轮协议下的历史参照。'
        '神经模型复杂度为可训练参数，Elastic-Net Cox 为非零系数，RSF 为树节点。'
        '表内性能指标为均值 ± 样本标准差。\n\n'
        + table.to_markdown(floatfmt='.4f') + '\n\n'
        '## Nnet-survival 诊断\n\n'
        '原删失似然通过公式对照，累计事件概率随危险率单调上升。'
        '五折中 36 月、60 月事件概率均超过 0.999。'
        f"以原 1–60 月平均风险排序，验证 C-index 为 {nnet.risk_score_cindex.mean():.4f}。"
        f"以 36 月和 60 月各自的概率排序，分别为 {nnet.risk_36m_cindex.mean():.4f} 和 "
        f"{nnet.risk_60m_cindex.mean():.4f}。"
        '原预测出现严重饱和，保留为训练与评分口径的诊断。\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    report()
