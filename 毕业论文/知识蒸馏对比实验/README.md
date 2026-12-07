# 毕业论文：知识蒸馏方法六组对比

固定归档GPU版病理CT教师（EAGLE Top25 Raw Virchow2+ABMIL，Radiomics七类KV、病理Query Cross-Attention，PAMT Top2 λ10），使用其同折Train预测与融合倒数第二层128维表征。只使用冻结多模态教师进行蒸馏，不加载项目单模态checkpoint初始化学生，不重新训练或替换论文四核心模型。

## 六组与固定设置

|方法|KD对象/实现|
|---|---|
|no_kd|仅原Cox，λ=0|
|mse|教师原始融合风险与学生风险的均方误差|
|fitnet|教师融合penultimate128与student penultimate64经Linear64→128适配层的MSE|
|rkd|患者间特征距离/均值归一化及方向夹角关系，SmoothL1距离+2×SmoothL1角度|
|probability_kl|教师/学生各自Train-only Breslow基线，将风险转为[24月内事件、24–60月事件、60月无事件]三段概率的KL(T||S)|
|listwise_kl|原风险集Listwise KL(T||S)，每个事件风险集内先风险/T，再Softmax，事件平均并乘T²|

公共配置：Radiomics413→128→64→1，Dropout0.25，Adam lr1e-4、WD5e-4、seed123、Cox32尾部合并、最多30epoch、patience10。全部学生从头初始化，同一v8五折721例/251事件，同一教师，各KD系数固定10，Listwise T=8。其余损失没有相同含义的温度参数，不强行加T。概率时间点固定24/60月，无参数搜索。

用户要求参数一致，因此本轮固定相同KD系数。不同KD损失量纲不同，该比较不等于各方法最优调参后的公平性能排序，也不应直接比较原始KD loss大小。拟合教师知识的附加模块只用于FitNet训练（约8320个参数）；学生部署预测仍为同一个DeepSurv，适配层不参与风险推理。各方法实例化同一适配层以保持backbone初始化/RNG一致，只有FitNet启用其梯度。

## 实现与来源

FitNet-style借鉴[FitNets](https://arxiv.org/abs/1412.6550)的中间表征提示与维度适配，未复制其原分类任务的分阶段训练。RKD-adapted借鉴[Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068)的距离与角度关系，1:2子项权重为本轮预设，不能称原论文完整复现。两组均只改变KD，不改变学生风险头或Cox目标。教师特征与风险均detach。

## 概率KL与随机序列

复用Test50已实现的稳定float64概率计算。教师基线只用对应Train风险和DFS；学生基线在每epoch前由完整Train eval风险刷新并detach，梯度只通过当前batch学生风险。这是交替基线校准近似。为了匹配训练机会，所有六组均执行相同的Train eval校准钩子，使用fork_rng恢复CPU/CUDA随机状态，并恢复模型mode，避免额外eval改变患者顺序和dropout。

Teacher Train风险先从已保存预测读取，再用实际归档权重重放核验。128维教师融合表征从最终risk Linear之前读取；患者行按case_id对齐，验证患者的训练目标数组保持NaN。学生特征来自同一次训练前向和同一dropout实现，不额外采样。

## 评价与后台入口

六个方法进程同时在GPU0启动，每个依次完成五折，共30次新学生训练。启动前统一生成五折教师目标。按Outer Val C-index选轮，与论文当前协议相同，非Nested；Teacher Train目标为其自身训练患者的预测，并非OOF，该限制与论文当前Listwise保持一致。不能将Teacher冻结后使用理解成Outer Val完全未用于研究/选轮。

选中checkpoint后统一eval重算Train/Val C-index、Cox和36/60月IPCW AUC。各组件训练损失与总损失分别记录。完成后自动重放全部checkpoint、复算指标、核验无KD与Listwise能否复现论文归档结果，生成summary.csv、fold_metrics.csv、training_curves.csv、report.md和verification.json。原四模型、十组融合比较和其他tests保持原样。

运行：`.radiomics_env/bin/python 毕业论文/知识蒸馏对比实验/launch.py`。状态在status.json，六组日志在logs/。权重、患者级预测与特征仅本地保存；本启动器不自动推送GitHub。
