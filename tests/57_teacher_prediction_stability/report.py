"""Reader-facing interpretation from public aggregate artifacts only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    assert json.loads((HERE/'verification.json').read_text())['complete']
    dist=pd.read_csv(HERE/'pairwise_distributions.csv')
    means=dist[dist.fold.eq('mean_of_folds')].set_index(['stratum','metric'])
    f=pd.read_csv(HERE/'fold_model_metrics.csv')
    sub=pd.read_csv(HERE/'model_subgroup_summary.csv')
    gain=pd.read_csv(HERE/'default_corrections_summary.csv')
    consensus=pd.read_csv(HERE/'consensus_error_summary.csv').set_index('stratum')
    catalog=pd.read_csv(HERE/'model_catalog.csv').set_index('name')
    summary=json.loads((HERE/'analysis_summary.json').read_text())
    compact=[]
    for group in ['Overall','EE','EC','EE_gap_gt24']:
        compact.append(dict(stratum=group,
            error_jaccard_median=means.loc[(group,'error_jaccard'),'median'],
            conditional_error_overlap_median=means.loc[(group,'error_conditional'),'median'],
            opposite_order_median=means.loc[(group,'opposite_order'),'median']))
    pd.DataFrame(compact).to_csv(HERE/'behavior_summary.csv',index=False)
    example_ids=['full_p25_k2_w10','full_p50_k7_w5','full_p10_k7_w5','full_p10_k4_w5','full_p25_k3_w1','full_p10_k7_w0.1']
    pivot=sub[sub.configuration.isin(example_ids)].pivot(index='configuration',columns='stratum',values='cindex_mean')
    correction=gain[(gain.stratum=='Overall')&gain.configuration.isin(example_ids)].set_index('configuration')
    example=pivot.join(correction[['corrected','destroyed','net_credit','delta_cindex_mean']]).reindex(example_ids)
    example.to_csv(HERE/'selected_configuration_examples.csv',index_label='configuration')
    factors=[]
    grid=pd.read_csv(ROOT/'tests/56_full_teacher_grid/teacher_rankings.csv')
    for key in ['patches','topk','pamt']:
        data=grid[grid.pamt>0] if key=='topk' else grid
        for value,d in data.groupby(key):
            factors.append(dict(factor=key,value=float(value),configurations=len(d),
                mean_val_cindex=float(d.val_cindex.mean()),min_val_cindex=float(d.val_cindex.min()),
                max_val_cindex=float(d.val_cindex.max()),zero_weight_excluded=key=='topk'))
    pd.DataFrame(factors).to_csv(HERE/'grid_factor_summary.csv',index=False)
    combined=f.merge(catalog[['patches','pamt']].reset_index(),left_on='configuration',right_on='name')
    controls=combined[combined.pamt.eq(0)][['fold','stratum','patches','cindex']].rename(columns={'cindex':'zero_pamt_cindex'})
    paired=combined.merge(controls,on=['fold','stratum','patches'],validate='many_to_one')
    paired['delta_vs_same_patch_zero']=paired.cindex-paired.zero_pamt_cindex
    paired.groupby(['configuration','stratum']).delta_vs_same_patch_zero.agg(['mean','std']).to_csv(HERE/'matched_no_pamt_comparison.csv')
    rho=means.loc[('Patients','spearman')]
    nondefault=gain[(gain.stratum=='Overall')&(gain.configuration.ne(summary['baseline']))]
    cmedian=float(nondefault.corrected.median());dmedian=float(nondefault.destroyed.median())
    fold_compact=[]
    for fold in map(str,range(5)):
        z=dist[dist.fold.eq(fold)].set_index(['stratum','metric'])
        fold_compact.append(dict(fold=int(fold),spearman_median=z.loc[('Patients','spearman'),'median'],
            error_jaccard_median=z.loc[('Overall','error_jaccard'),'median'],
            opposite_order_median=z.loc[('Overall','opposite_order'),'median']))
    pd.DataFrame(fold_compact).to_csv(HERE/'fold_behavior_summary.csv',index=False)
    a,b='full_p25_k3_w1','full_p10_k7_w0.1'
    def matrix(file):return pd.read_csv(HERE/file,index_col='configuration')
    near_rho=matrix('spearman_fold_mean.csv').loc[a,b]
    near_jac=matrix('error_jaccard_Overall_fold_mean.csv').loc[a,b]
    near_flip=matrix('opposite_order_fold_mean.csv').loc[a,b]
    text=f'''# 144组教师验证预测行为诊断

## 结论

这些配置共享较大一部分预测排序与错误，但并非相同模型。折内Spearman相关先对同一模型对取五折均值，再在10,296个模型对上汇总：中位数{rho['median']:.4f}，5%–95%范围{rho['q05']:.4f}–{rho['q95']:.4f}。同时，模型两两在约{means.loc[('Overall','opposite_order'),'median']:.2%}的可比较患者对上给出相反风险排序，EE对中约{means.loc[('EE','opposite_order'),'median']:.2%}。不能把接近的C-index解释为预测完全没变化。

多数配置的净增益很小：相对默认GPU教师，143个非默认配置的纠正数中位数为{cmedian:.0f}对，破坏数中位数为{dmedian:.0f}对，两者分别统计；净正确信用的中位数为{nondefault.net_credit.median():.0f}对。说明局部排序变化带来的获益和损失经常相互抵消。

## 1. 排序相关性和错误集合重合

下表每个模型对均先计算折内指标，再取五折算术平均，最后汇总模型对中位数。条件错误重合率对两个方向分别计算，避免依赖模型排列顺序。Jaccard为错误交集/错误并集；条件重合率为“模型A的错误中，也被模型B预测错的比例”，二者分母不同。

'''+pd.DataFrame(compact).to_markdown(index=False,floatfmt='.4f')+'''

不同配置的错误确实高度共享，但远非完全重合。Overall条件错误重合率中位数约80%，意味着仍有一部分错误会被其他配置纠正；该比例不能解读成80%的患者都错。约10%的相反排序也不是10%的患者，而是当前可比较患者对。

`chance_error_jaccard`仅为按各模型边际错误率计算的独立近似参照（期望交集/期望并集之比），不是精确随机Jaccard期望、置换检验或真实独立性假设；本报告不以此给出显著性结论。

## 2. 共同困难主要集中在哪些患者对

'''+consensus[['pairs','always_wrong','wrong_ge80','always_correct','always_wrong_fraction','wrong_ge80_fraction','mixed_correct_wrong_fraction']].to_markdown(floatfmt='.4f')+f'''

共{int(consensus.loc['Overall','pairs']):,}个折内可比较患者对，其中{int(consensus.loc['Overall','always_wrong']):,}对在144组里始终严格错误。EE始终错误比例为{consensus.loc['EE','always_wrong_fraction']:.2%}，高于EC的{consensus.loc['EC','always_wrong_fraction']:.2%}；至少80%配置都错的EE比例为{consensus.loc['EE','wrong_ge80_fraction']:.2%}。

与此同时，{consensus.loc['Overall','mixed_correct_wrong_fraction']:.2%}的Overall患者对、{consensus.loc['EE','mixed_correct_wrong_fraction']:.2%}的EE患者对在144组中既出现过正确也出现过错误。模型数量多时，这种“至少一组不同”更容易出现，不能把它直接当成可恢复的泛化收益或提出验证集挑模型的oracle方案。

## 3. 相同总体C-index可以掩盖不同EE/EC行为

'''+example.to_markdown(floatfmt='.5f')+f'''

表中Overall/EE/EC均为五折各自C-index的算术平均；纠正/破坏/净信用则是五折患者对计数之和。两种加权口径不能混用。所有基准纠错分解都已逐折核对：纠正−破坏+并列半信用变化，严格等于正确信用变化。

总体C最高的`{a}`为0.759750，另一个`{b}`为0.759748，几乎相同；但两者折均Spearman仅约{near_rho:.4f}、错误Jaccard约{near_jac:.4f}、相反排序约{near_flip:.2%}。这是“指标相同并不代表预测相同”的直接例子，示例按既有结果选取，不是独立验证。

默认教师EE为{pivot.loc['full_p25_k2_w10','EE']:.4f}；总体C最高配置EE为{pivot.loc[a,'EE']:.4f}，EC却从{pivot.loc['full_p25_k2_w10','EC']:.4f}提高到{pivot.loc[a,'EC']:.4f}。综合排名第一的Top50/Top7/权重5也呈现EC改善、EE下降。因此，单纯选总体C最高或原四项综合分第一，并不能保证事件先后排序更好。

先前的Top10/Top4/权重5则在当前队列中同时改善EE和EC。它是行为上值得保留的候选，但利用本次额外诊断再次挑选同一外层验证模型，会增加选择偏差，不能据此宣称稳定获益。

## 4. 参数平均相似，不等于参数完全无效

144组总体Val C-index均值为{summary['grid_mean_cindex']:.6f}，四组零PAMT均值为{summary['zero_pamt_mean_cindex']:.6f}，与用户提供的汇总一致。这是当前网格上的描述性平均，不证明每种对齐都无效。`matched_no_pamt_comparison.csv`另外按相同Patch数、相同fold进行匹配；TopK的因素均值排除权重0等价项，避免因K2多记四个零权重模型而改变组权重。

## 5. 能确认和不能确认的机制

能确认：不同配置在当前验证队列上具有相似的整体排序、共享大量困难患者对，同时仍引起相当数量的相反排序；纠错与破坏抵消，且EE/EC的变化方向可能相反。这比“模型完全没有变化”更符合实际。

不能确认：这些排序来自相同的具体组织形态、现有特征的信息已用尽、病例结局不可预测，或Cross-Attention/PAMT中的某个模块是根因。这里只用了预测，没有干预信息来源、重训模型或进行病理学验证。

这些结果支持暂停当前参数范围的进一步寻优，但不能保证任何新方法无效。尤其不能按验证集中每个患者对的对错挑模型、筛Patch或直接做oracle融合后宣称泛化提升。

## 核验与范围

144组×721例共103,824条验证预测逐一核对病例、fold和标签；720个fold/model的C-index均重新计算，并与原结果一致。5折原始风险不直接拼接计算相关性，所有患者对都限制在同折验证集内。风险并列按1e-8容差和0.5信用处理；时间相同双事件不比较，事件/删失同时允许比较，单元测试与scikit-survival核对。

模型对共享模型、患者对共享患者，本文不把它们当作独立样本做P值检验，也未提供涵盖重训、选轮和多次搜索的不确定区间。所有结论限定于这些固定模型与721例内部队列。

病例级风险、困难度及患者对明细位于private，不上传。公开CSV和矩阵只有模型配置、聚合计数和指标。本次没有重新训练模型。
'''
    (HERE/'report.md').write_text(text)


if __name__=='__main__':main()
