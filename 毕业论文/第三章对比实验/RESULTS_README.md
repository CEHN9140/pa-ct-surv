# 第三章十组对比实验：已完成结果

10组方法均完成v8五折，50个方法/折记录，每组覆盖721例患者、251个DFS事件。新增六种融合方法共30次训练；E01/E02/E10复用核验后的15个已有模型；E05固定风险融合，无额外训练。

|编号|方法|输入与融合|
|---|---|---|
|E01|WSI-only|固定EAGLE Top25、Virchow2 CLS1280、普通ABMIL，不L2|
|E02|CT-only|413维Radiomics，DeepSurv式413→128→64→1|
|E03|Concat|病理ABMIL256与CT编码64拼接，融合预测|
|E04|Gated Fusion|CT64→256，与病理256进行患者级向量门控|
|E05|Late Fusion|两单模态风险分别以对应训练折统计量标准化，固定0.5/0.5相加|
|E06|PORPOISE-adapted|双模态门控、降维、附加常数1的Kronecker积及skip融合|
|E07|MCAT-adapted|CT七组Query、病理25个KV，双分支Transformer及门控池化|
|E08|MOTCat-adapted|官方POT非平衡OT替代CoAttention，保留双分支编码与池化|
|E09|SurvPath-adapted|CT内自注意力和双向跨模态注意力，不含病理自注意力，模态独立MeanPool|
|E10|Ours|病理Query/CT七组KV CrossAttention，与独立病理ABMIL表示拼接；融合Cox+10×PAMT Top2点积对齐|

文献方法均为统一病理-CT输入及标量Cox风险头下的适配，并非原论文全部实验设置的复现。PORPOISE/MCAT/MOTCat/SurvPath的原始非影像模态在此替换为Radiomics。六组新增融合网络均新初始化联合训练，没有从项目已训练单模态权重初始化教师。

## 训练与评价

固定v8五折、seed123、Adam lr1e-4、WD5e-4、Dropout0.25、Cox风险集32并合并尾组，最多30轮、patience10。外层验证C-index选择各折最佳Checkpoint；最终Train指标在该Checkpoint的eval模式下对完整训练折重算。36/60月AUC采用对应训练折删失分布作IPCW。五折标准差为样本标准差ddof=1，EE/EC与总体C-index分别报告。

既有Radiomics无标签过滤使用了完整CT队列的特征分布；每折Z-score仅拟合训练患者。历史复用组训练设备记录为CPU，新增模型训练使用GPU，已核验已有权重重放风险和最终指标。历史训练耗时未保存，表内留空，不以重放耗时冒充训练时间。Late Fusion额外可训练参数量为0，推理仍依赖两组源模型；其参数量不能解释为整个系统没有参数。

结果属于经过多次探索、外层验证选轮的内部交叉验证，不是Nested CV或独立外部测试。相近均值不构成统计优越性证据。

## 公开文件

- `report.md`：十组五折均值±标准差。
- `summary.csv`：机器可读汇总、参数量及可用训练耗时。
- `fold_metrics.csv`：50个方法/折的Train/Val、AUC、EE/EC等指标。
- `per_fold_ranks.csv`：各折Val C-index描述性排名，不是显著性检验。
- `status.csv`：十组均为complete。
- `final_validation.json`：患者/折/标签/OOF覆盖及有限指标校验记录。
- `background_completion.json`：六个新增训练任务成功退出记录。

本次仅发布汇总数值、报告和校验记录，不发布模型权重、原始特征、逐患者风险/身份、图像、运行日志或其他实验。实现代码和完整模型仍保存在本地实验目录。
