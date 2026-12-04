# 第三章十组对比：统一GPU重训

旧结果已删除。本轮入口为`../GPU统一重训/launch.py`，所有神经网络从头在GPU训练，E01/E02/E10与四核心共享本轮结果，E05按本轮病理/CT风险计算固定Late Fusion。请勿使用旧导入入口恢复历史权重。

## 方法与适配

|编号|流程|关键维度与机制|
|---|---|---|
|E01|原普通ABMIL|固定25×1280 Virchow2 CLS；1280→512、Attention128、池化后256→1|
|E02|原Radiomics DeepSurv|413→128→64→1|
|E03|新初始化ABMIL+CT编码+Concat|PA256和CT64直接拼接，320→256→128→1（两隐藏层沿用主流程LayerNorm）|
|E04|相同编码+向量门控|CT64→256，g=sigmoid(Linear512→256)，g×PA+(1−g)×CT，256→128→1|
|E05|固定Late Fusion|各源风险按对应完整Train均值/总体SD标准化，0.5/0.5融合；无训练|
|E06|PORPOISE-adapted|相同患者编码，CT64→256；双门控降至32，各附常数1，33×33 Kronecker、1089→256、原特征skip768→256→1|
|E07|MCAT-adapted|PA1280→256；七组各两层SNN256；CT Query7/PA KV25，单头CoAttention；两独立2层8头Transformer、FF512；两门控池化及rho；concat512→256→256→1|
|E08|MOTCat-adapted|同E07后续分支；逐向量最小值平移、平方cdist/max；均匀质量，POT非平衡OT 25×7；P.T乘未平移PA；完整25 token，无micro-batch及额外OT损失|
|E09|SurvPath-adapted|七组SNN、PA线性投影256；官方实际单头128、cc/cp联合softmax、pc独立softmax、不算pp；无残差；FF128、LN、各模态MeanPool，256→64→1|
|E10|原正式Ours|病理Query/七组CT KV CrossAttention+病理ABMIL拼接；融合Cox+10×PAMT Top2点积对齐，完全沿用已选配置|

复用网络结构不等于加载单模态训练权重。六种新增融合模型全部新初始化、联合训练；仅E05作为风险融合比较使用单模态模型输出。

来源：[PORPOISE](https://github.com/mahmoodlab/PORPOISE)、[MCAT](https://github.com/mahmoodlab/MCAT)、[MOTCat](https://github.com/Innse/MOTCat)、[SurvPath](https://github.com/mahmoodlab/SurvPath)。具体源码片段、官方commit与许可证记录在`references/`。上述四者均为改变模态及风险头的适配复现，不是原论文完整实验复现。

PORPOISE/MCAT参照代码适用GPL-3.0，保留来源和许可文件。所核查的MOTCat/SurvPath仓库根目录未提供明确许可证；此处留作本地研究适配，没有自动发布源码。POT本地依赖保留其许可文件。

## 数据与训练

沿用721患者、251事件、v8固定五折；从文件读取413列以及七组索引，分别6/89/101/38/79/70/30维。所有病理输入严格检查25×1280，不重新筛选，不L2。模型内部提供显式有效Patch mask，不对实际队列添加假Patch。

Adam lr1e-4、WD5e-4、Dropout0.25、seed123、Cox风险集32并合并尾组，最多30 Epoch、patience10。复用`pact_train.train_pact`，保留主流程Breslow Cox与外层Val C-index选轮。MHA的内部Dropout按文献结构：MCAT CoAttention为0，Transformer为0.25。每折重新初始化。

MOTCat使用POT 0.9.6.post1，显式`reg_type='entropy'`保留早期POT的熵正则语义，避免新版默认KL改变目标；reg=0.1、reg_m=0.5，detach代价与传输计划，仅通过加权Value及独立CT分支传播梯度。零代价矩阵不除零。

## 指标、日志与限制

每轮在固定Checkpoint的eval模式重算完整Train/Val Cox与C-index，记录`train_log.csv`，不会消耗训练随机序列。`training.log`仍保留原Trainer打印的在线Train C-index，二者已明确区分。最佳Checkpoint最终Train指标均完整重算；AUC36/60用本折Train估计删失分布。EE/EC按Harrell可比较患者对分解，含同时间事件-删失对与风险同分0.5。

本轮所有神经网络均从头在GPU训练。E01/E02/E10共享四核心对应的新训练结果，不导入历史权重或预测；核心日志由原训练器记录，最终Train指标在固定最佳模型的eval模式下重新计算。六种融合对比的每轮完整Train/Val诊断沿用原实现。未逐折测量的训练耗时记为null，不根据总耗时伪造。

Radiomics既有413维过滤用了完整CT队列无标签分布，每折Z-score仅用Train拟合。外层验证用于选Epoch，且该队列已反复探索；不是Nested CV或独立外部验证。保持这些既有设置以完成一致比较，不将结果解释为无偏外部验证。

## 运行命令

在仓库根目录，使用具备GPU访问的环境：

```bash
.radiomics_env/bin/python 毕业论文/第三章对比实验/run.py --method E07 --fold 0
.radiomics_env/bin/python 毕业论文/第三章对比实验/run.py --method E07
.radiomics_env/bin/python 毕业论文/第三章对比实验/launch.py
.radiomics_env/bin/python 毕业论文/第三章对比实验/reuse.py --method E01
.radiomics_env/bin/python 毕业论文/第三章对比实验/summarize.py
```

`launch.py`后台启动六个GPU进程，每个进程顺序完成五折，结束后自动汇总。`launch.lock`避免重复启动；已有完整折自动跳过，不覆盖半成品，重启前必须查明失败原因。E05在E01/E02归档核验完成后用`reuse.py --method E05`计算。全批次流程见`run_all.py`。

## 输出

- `results/E编号/seed_123/fold_0…4/`：配置、最佳权重、预处理器（新训练）、日志、Train/Val预测、指标、参数量、训练耗时及完成标记。
- `results/E编号/seed_123/oof_predictions.csv`：五折完成后721例折外预测；不跨折直接比较原始Cox风险大小。
- `fold_metrics.csv`、`summary.csv`、`report.md`：十组逐折结果及五折均值、样本标准差ddof=1；未完成组明确pending。
- `smoke/`：真实fold0单Epoch训练检查，绝不作为正式结果。
- `running.json`、`logs/`、`background_completion.json`：后台PID、运行日志与退出状态。

按用户要求公开本轮GPU逐折指标、汇总报告及运行参数；权重、预处理器、患者级预测、大型日志和图像保留本地。
