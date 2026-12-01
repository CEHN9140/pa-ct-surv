# test45：共享UNI原型、固定Offset、教师增量恢复

本目录实现附件最后三项验证，全部沿用721患者、251事件和v8五折。代码与新结果完全留在本目录；不修改主流程、毕业论文存档、特征文件及划分。不训练双分支学生，不新增对齐损失。

## A：预后信息来自组成还是类内差异？

使用全WSI原始UNI1024，不使用EAGLE Top25。每折只从Outer Train患者各抽至多128 Patch，固定seed123，原始欧氏空间MiniBatchKMeans16类：batch2048、n_init3、max_iter100。没有L2、PCA或标准化。患者共享中心，绝非每张WSI各自聚类。对全部Patch分配原型，比例=count/N，残差=组内原始特征均值−中心；空类残差0、mask排除。

|组|患者表征与预测器|
|---|---|
|A0|新训练Full UNI普通ABMIL，1024→512、Attention128、post256→1|
|A1|Full UNI全局Mean1024→Ridge-Cox|
|A2|16维形态比例→Ridge-Cox|
|A3|16×1024残差，组共享1024→128，masked Attention128→32→1，post64→risk|
|A4|同A3患者特征64拼接比例16，80→64→risk|

Ridge-Cox复用test40已验证的alpha网格1/10/100/1000/10000/100000、训练折内3折选择，Scaler仅拟合相应读出训练患者。原型固定于Outer Train：内层Ridge选参不重新聚类，因此不是完全嵌套的聚类选参流程。A0/A3/A4沿用v8的Outer Val选Epoch规则，30轮/patience10，不与历史0.7452直接归因比较。所有A模型用相同实际输入和本次A0比较。不同A模型容量不同，正则化与表示改变共同构成完整方案比较。

这些原型仅是UNI空间的特征模式，没有组织标签，不称为已验证的肿瘤、间质等组织类型。逐患者Patch分配保存在各折prototypes目录，可后续回到WSI，当前不自动生成额外图像。

## B：固定基础风险后，交互是否还有增量？

EAGLE Top25 Virchow2 CLS1280 + 同413维Radiomics。基础风险模型全部新训练；不是把单模态权重加载进增量分支。三折交叉拟合：对每个HELD，补集内再80/20 FIT/STOP选基础模型Epoch，然后新初始化、补集重训；预测HELD。每个模型以自己补集训练风险均值/总体SD校准，外层Val使用同三个模型的校准风险平均。PA和CT分别校准，B0=.5 PA+.5 CT。

|组|最终风险|
|---|---|
|B0|固定基础风险，无增量训练|
|B1|基础+新初始化病理增量|
|B2|基础+新初始化CT增量|
|B3|基础+两个不交互的单模态增量之和|
|B4|基础+病理Query/CT七组KV Cross-Attention增量（无PAMT）|

所有增量最终Linear权重/偏置零初始化，使初始预测精确等于固定基础风险。仅Cox(base.detach()+delta)，不回传基础模型。B4复用现有CrossAttention/独立ABMIL拼接结构，去掉未受监督的分支risk-head参数。B1/B2编码结构使用ABMIL/DeepSurv，增量头宽64。B3两个独立风险头的宽度按B4总参数量确定，使总量差<1%；其头较宽，属于容量匹配而非相同预测头对照，实际宽度保存在结果。

**选择增量Epoch时也隔离基础模型：** Outer Train固定80/20 FIT/STOP；只在FIT内部生成新交叉拟合基础风险，STOP不进入任何基础训练或选参。用FIT训练增量、STOP选轮；再新初始化增量，在完整Outer Train及其另行交叉拟合的固定基础风险上训练选定轮数，Outer Val只评估最终一次。这样避免STOP标签通过FIT患者的基础风险间接进入训练。

每折新增基础模型24次训练（两个训练池×3 HELD×2模态×选轮/重训），五折120次；增量分支4组×选轮/重训×五折40次；A三种神经网络五折15次。共175次神经网络训练，另有低容量读出；这些都是小输入诊断，非175套新主流程方法。共享模型/风险在本目录缓存，不重复训练教师。

## C：教师比CT多出的预测差异能被CT恢复吗？

复用test37严格OOF PAMT-w10教师风险，逐折核对cohort SHA、标签、3个HELD/FIT/STOP/refit患者集合。训练T每患者只来自未使用其DFS标签训练或选轮的教师；验证T是同三模型校准风险平均。不加载该教师/单模态权重初始化任何网络。

使用B完整Outer Train交叉拟合CT基础风险C，与T均采用各自refit训练统计量校准。delta=T−C不是纯病理知识，也不是已证明正确的风险修正。Ridge(X_CT→delta)用Outer Train内3折目标MSE选alpha，预测C+delta_hat；报告Train/Val R²、Spearman、RMSE及DFS指标。

同时计算CT自风险恢复、整体教师风险恢复、DFS Ridge-Cox、它们与CT的预定等权集成。集成风险仅按训练预测作Z-score，无外层验证权重搜索。C+真实delta仅验证代数恒等式等于教师，不是可部署CT模型。

CT/教师训练目标来自单个HELD模型，Val为3模型平均，有集成降噪差异，需保留这一限制。读出内层CV使用预先计算的交叉拟合目标，不为每个读出内层折重训练目标来源，因此不宣称完全Nested流程。比较主要在本次一致源模型/风险下进行，历史CT0.7184及Ridge+CT0.7300仅作上下文。

## 共同训练与评价

seed123、Adam lr1e-4、耦合WD5e-4、Dropout0.25、Cox风险集32合并尾组，最多30轮/patience10，无scheduler或额外正则。每次训练先按预定epoch种子排列患者，所有分支共享患者顺序；不同网络Dropout张量维度不同，不能声称随机掩码完全相同。新源CT也逐患者前向再组成Cox32，与历史CT向量化Batch32的随机轨迹不同。

固定checkpoint eval重算Train指标；最终Train/Val同时报告C-index、EE/EC（含Harrell同时间事件-删失对、风险同分0.5）、36/60月IPCW AUC、全折Cox。各模型的校准/标准化只拟合当前训练患者。保留既有全CT队列无标签过滤413维的探索性限制。

## 运行与输出

```bash
.radiomics_env/bin/python -m unittest discover -s tests/45_prototype_offset_transfer -p 'test_*.py'
.radiomics_env/bin/python tests/45_prototype_offset_transfer/prototypes.py --smoke
.radiomics_env/bin/python tests/45_prototype_offset_transfer/offset_transfer.py --fold 0 --smoke
.radiomics_env/bin/python tests/45_prototype_offset_transfer/launch.py
```

真实数据烟测通过后，launch后台启动一个A五折任务和五个B/C外折任务，共六个worker。所有依赖显式GPU；禁止悄悄退回CPU训练。聚类和Ridge在CPU计算。A烟测仅用64名训练患者、固定alpha10000检查读出及一轮训练，原型仍仅从对应外层训练患者建立；正式实验使用完整训练折与全部预定alpha网格。

- `private/A/fold_k`：原型、分配、比例/残差、A0–A4模型与预测。
- `private/BC/fold_k/full_sources`及`selector_sources`：可审计的交叉拟合来源、选轮/重训日志、校准和模型。
- `private/BC/fold_k/B0…B4`：增量模型、选轮/重训、预测及修正风险。
- `private/BC/fold_k/C`：增量目标、恢复模型、对照、R²和DFS指标。
- `logs/`、`status.json`：后台进度；`smoke/`与正式结果分离。
- 完成后`results/`：逐折、均值/样本SD、配对患者Bootstrap、结果报告及验证记录。

重复使用的队列、单种子与多重探索均限制结论；Bootstrap仅条件于固定模型，不覆盖训练/选模不确定性。不把患者对或Patch当独立样本，不宣称UNI信息上限或唯一过拟合原因。训练脚本不自动执行Git操作。经用户明确授权后，仅发布本目录代码、配置及汇总数值；不发布原始特征、模型权重、患者级预测、图像或日志。完成记录中的pushed字段保留生成时状态，实际发布以GitHub提交记录为准。
