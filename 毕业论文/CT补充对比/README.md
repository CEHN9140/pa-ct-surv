# CT 补充对比

复用论文归档 Elastic-Net Cox 与 RSF 官方默认配置。它们在训练折拟合，超参数固定。复用的原论文 KD-KL 学生按外层验证选轮，其指标属于历史参照。

本轮只改变 Cox MLP 的隐藏宽度，保持 413 维输入、Cox 损失、Dropout 0.25、Adam 及学习率 1e-4。新增 Cox-Time 和 PC-Hazard 按 pycox 示例使用 32→32 隐层、BatchNorm 和 Dropout 0.1。在此任务上采用相同的 v8 内外层协议和优化预算。

- Cox-Time 将训练集标准化的随访时间拼入特征，每个事件从其训练风险集随机采一个对照。使用单对照 Cox 损失，以训练数据估计时变模型的 Breslow 基线。
- PC-Hazard 采用训练集最大随访时间确定 10 个等距节点、9 个区间，损失使用分段累积风险和末段暴露比例。两种模型使用 1–60 月平均累计事件风险计算 C-index，以 36、60 月各自的累计风险计算对应 IPCW AUC。
- 每折在 80/20 事件分层 FIT/STOP 上选轮。然后重置同一初始化，在完整外层训练折按选定轮次重训，外层验证用于最终评价。每阶段的标准化仅在该阶段训练集拟合。
- `nnet_audit.csv` 复核原 Nnet-survival 的风险方向、删失似然与原验证结果。原轮次选取保留，结果用于诊断。36、60 月各折全部患者的预测事件概率超过 0.999。

[Cox-Time 官方示例](https://github.com/havakv/pycox/blob/master/examples/cox-time.ipynb) · [PC-Hazard 官方示例](https://github.com/havakv/pycox/blob/master/examples/pc-hazard.ipynb) · [Nnet-survival 源码](https://github.com/MGensheimer/nnet-survival/blob/master/nnet_survival_pytorch.py)
