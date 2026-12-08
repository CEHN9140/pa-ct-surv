# Test76：完整视图＋病理子袋的风险一致性

A复用Test65最佳PAMT教师。B使用完整25-token视图和随机保留20-token的视图，CT输入完全相同；两视图各计算Cox和PAMT后取平均。C与B相同，再加lambda1的原始风险MSE，双侧均接收梯度。B/C各五折，共10次新GPU从头联合训练。

## 固定设计

- 每患者独立随机无放回移除5/25个病理token，保留原顺序；真正删除token，不用零填充。
- Cox始终在同样32个患者的两套风险向量上分别计算，再取平均，不叠成64人风险集，不复制事件。原合并尾批规则保留。
- PAMT Top4、权重0.1，两视图PAMT取均值；tau1，模型参数量不变，Cox与PAMT整体权重不翻倍。
- B/C模型初始权重相同，采样Generator种子10000+123+fold，独立于患者shuffle与Dropout随机流，两组规则和初始流相同；随训练轮次每次重新采样。
- 每患者两个前向、每风险批次一次Adam更新；B/C每步计算预算、最大30epoch、patience10协议相同。实际早停epoch可能不同，不声称总更新数完全相同。
- EAGLE Top25 Virchow2原特征、Radiomics413维训练折Zscore、v8原五折721人251事件、seed123、Adam lr1e-4、WD5e-4、dropout0.25、Token Concat+Max Pool、风险头256→128→1。
- 教师所有分支从头联合训练，不加载项目训练的单模态权重。验证/选模/最终常规指标均使用完整25token，Outer Val C-index选首个最佳epoch，非Nested CV。

lambda1及20%移除率是预先固定的首轮默认，不做搜索。训练两视图正常独立Dropout，因此一致性同时包含子袋及整个模型Dropout的扰动；不把它误称为纯病理移除效应。C没有stopgradient、风险中心化或EMA教师。

## 检查及输出

test_models.py核验原25-token前向、参数和随机状态完全匹配，20-token无放回及原顺序、独立采样流、分开风险集的损失公式、一致性双侧梯度、两模态梯度，以及实际双视图训练和全视图验证调用。
先运行test_models.py --gpu，再运行launch.py并行后台启动10个GPU worker，不允许CPU训练回退。

自动汇总Train/Val C-index、AUC36/60、EE/EC、训练损失组成与风险张量处梯度。最终在eval模式对Train/Val分别使用10次固定子袋，跨模型共享fold/split/repeat采样种子，统计子袋C、风险MSE/方差归一化MSE、风险std、Spearman、可比较患者对翻转比例。
补充固定checkpoint下CT输入置零、病理输入置零的C-index。置零为分布外干预，不作为模态贡献的精确归因；原始风险MSE受尺度影响，也不单独作为有效性证据。
最后回放15模型30组Train/Val预测并核对预处理、C-index及AUC。

## 方法范围

本实验是简单的同患者多视图风险一致性，不是InterMix复现，不跨患者mixup，不生成伪标签。
参考动机来自稳定子袋相关研究：[InterMix](https://pubmed.ncbi.nlm.nih.gov/40705592/)，DOI10.1109/TMI.2025.3592359；原文还包含子袋筛查和互补混合，本轮没有采用这些模块。
单种子、历史基线筛选、Outer Val选轮及同队列反复探索等限制保留。不改主流程、毕业论文或既有特征。患者预测、图像和权重仅保存在本地。
