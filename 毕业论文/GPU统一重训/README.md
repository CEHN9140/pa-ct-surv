# 毕业论文统一GPU重训

本轮替换毕业论文中旧CPU或混合执行环境的结果。用户明确要求删除论文范围内旧结果；原始特征、主流程历史实验和tests不动。

四个核心：E01病理EAGLE Top25 Virchow2 CLS raw普通ABMIL；E02 Radiomics413 DeepSurv；E10单向Cross-Attention教师、7类CT KV、PAMT Top2权重10；E11同构CT学生，Cox+10×风险集Listwise KL，T8，教师来自本轮同折E10。所有核心均由原主流程训练器重新训练，严格要求CUDA，无CPU回退。教师不从项目单模态权重初始化。

第三章十组：E01/E02/E10与四核心共享本轮训练；E03 Concat、E04 Gated、E06 PORPOISE-adapted、E07 MCAT-adapted、E08 MOTCat-adapted、E09 SurvPath-adapted复用已实现的结构与训练程序重新训练。E05等权Late Fusion按本轮E01/E02训练集风险均值方差标准化后融合，不是神经网络训练。

固定原v8五折721人251事件；Adam lr1e-4、WD5e-4、Dropout.25、seed123、30epoch、patience10、Cox32合并尾部，按Outer Val C-index选最佳checkpoint（不是Nested CV）。所有GPU只使用0号卡，患者/特征/划分不变。原训练器的训练/评估批处理方式保持不变；统一设备不代表所有架构的输入前向批次均相同。

执行 `launch.py`，最多4个GPU进程并行，依赖满足后自动训练学生和计算Late Fusion。状态`status.json`，日志`logs/`。核心结果保存在原四个论文模型目录，十组对比保存在`../第三章对比实验/results/`。完成后自动重建四模型和十组汇总，核对55个模型折结果的患者覆盖、标签、C-index和AUC。10种独立神经网络各5折，共50次训练，另5折固定Late Fusion。

本轮只复用公共预提取特征、现有代码与参数配置。旧权重与旧预测不作为训练或选模输入。不自动push。
