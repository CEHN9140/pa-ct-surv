# SurvRNC源码核对与迁移边界

来源：MICCAI2024论文 https://papers.miccai.org/miccai-2024/paper/3191_paper.pdf
官方代码 https://github.com/numanai/SurvRNC ，固定commit67429760c99bc707baf8b57f30fe125a56e11a5b。
vendor/rnc_loss_official.py为原文件快照，遵循并保留vendor/LICENSE的MIT许可。

## 官方实现核对

- ProgRnCLoss(features, y_times, y_events)直接接收[N,D]；event=1表示事件、0表示删失，与本项目一致。
- FeatureSimilarity使用负欧氏距离，不是余弦相似度；默认温度2，不确定样本权重在源码中固定0.5。本轮不对z做额外L2归一化。
- 六类anchor/positive删失与位置关系由_func字典指定，输出1确定负样本、2不确定、0忽略。测试逐项对照原_func，包括并列观测时间。
- 官方main.py在影像双视图数据集分支拼接视图，ProgRnCLoss本身没有强制双视图。main.py也支持单视图输入，并在批次事件数>2时启用辅助损失。本轮不复制患者或增加增强，保留>2事件保护。
- 本轮L=Cox+0.1PAMT+betaSurvRNC，beta为0.01、0.1、1。PAMT权重0.1和SurvRNC不确定关系权重0.5是不同参数。

## 发现的论文/代码差异及本轮选择

论文Eq1/2的分母为sum_k w[a,p,k] exp(sim(z_a,z_k)/T)。官方ProgRnCLoss却从exp_logits删除anchor行列，将候选之间sim(z_p,z_k)放入分母；time_diff.fill_diagonal_(0)又排除了正样本自身。
论文Eq1的距离集合包含正样本及>=距离并列，源码先使用严格左/右outside区间，某些并列被忽略；官方只平均具有负比较对象的行与anchor，论文Eq3平均所有非自身正样本。

本轮不把这几个不同的目标混为一谈，明确选择：

1. 保留官方删失关系分类表。
2. 分母采用论文的anchor-to-candidate相似度，纳入positive自身（权重1）。只有positive的分母产生零损失，仍纳入平均。
3. anchor与positive均为事件患者时，真实距离已知，候选事件距离按>=，包括时间或距离并列；删失候选在右侧越过距离边界时为确定，否则为0.5不确定。其余混合删失anchor/positive情况沿用官方分类表的边界约定。
4. 按论文平均所有非自身正样本，使用logsumexp避免下溢；小于3个患者或小于3个事件的批次返回带合法零梯度路径的0，不产生NaN。

因此准确名称是“参照论文分母、沿用官方删失关系表的单视图SurvRNC适配”，不是官方损失原样复现。没有额外启动官方索引版本训练，以避免混入新的实验组；不能据此声称完全复现原文数值。

## 测试及公平性

- 官方删失分类表逐项一致。
- 修正损失与独立逐anchor/positive/negative循环的值及梯度一致。
- 全事件时退化为单视图普通RNC，包括距离并列；患者重排不改变损失，月份到天的正线性时间单位变换不改变关系。
- 全删失/低事件/小批次返回安全零值；示例A6事件/B8事件下，C24事件、D48删失为确定更远，E7删失为不确定。
- 教师参数量、参数初始值、risk与PAMT前向、Dropout随机状态与Test65原模型相同。
- 无新增预测头或投影；RNC仅用原256维池化特征，梯度能到达病理/CT编码器，不直接监督风险头。
- beta0时，含梯度及额外eval监控的本地训练器，两epoch选中checkpoint与原train_pact逐参数完全一致；额外Train eval保存/恢复随机状态，不影响后续shuffle/Dropout。

主流程pact_train.py完全保留，本地trainer.py只在同一Cox风险批次内累积特征后计算辅助损失。epoch日志中的online Train C与最终eval Train C区分记录。
