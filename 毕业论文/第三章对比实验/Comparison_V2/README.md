# 第三章对比实验 V2

- [01 模态输入对比](01_模态输入对比/report.md)复用四个基础模型，保留原病理–CT 教师和 0.7299 的 DeepSurv-style CT Student + Listwise KD。
- [02 融合策略对比](02_融合策略对比/report.md)复用七种已完成的 Cox-only 融合策略，统一实验名称。
- [03 CT 生存模型对比](03_CT生存模型对比/report.md)在原 pact_v8 五折重跑六类传统模型，复用两组已锁定的 GPU 神经模型。

- [03 实验三扩展与官方默认配置结果](03_CT生存模型对比/官方默认配置/report.md)汇总三类 CT 对照的五折性能、参数或节点数量、权重与推理包大小及设备计时。

## CUDA 适配与来源

- Ridge-Cox 使用 Breslow Cox 部分似然与 L2 惩罚。LASSO 和 Elastic-Net 使用相同部分似然与固定比例的 L1／L2 惩罚，每条路径用 30 个 alpha 和带回溯的近端梯度拟合。使用固定 Torch CUDA 求解器，不调用 scikit-survival 的 CPU 优化器。 [CoxPH 源码](https://github.com/sebp/scikit-survival/blob/v0.25.0/sksurv/linear_model/coxph.py) · [Coxnet 源码](https://github.com/sebp/scikit-survival/blob/v0.25.0/sksurv/linear_model/coxnet.py)
- RSF 使用有放回患者抽样、随机特征、CUDA log-rank 切分和叶节点 Nelson–Aalen 风险。叶节点大小以该树的 bootstrap 抽样行数计算。 [RSF 方法与官方实现入口](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.ensemble.RandomSurvivalForest.html)
- GBSA 使用 Cox 负梯度拟合浅回归树，预测风险为逐轮收缩后的加和。 [GBSA 源码](https://github.com/sebp/scikit-survival/blob/v0.25.0/sksurv/ensemble/boosting.py)
- 线性 Survival SVM 使用平方排序 hinge 和删失感知的对数时间回归。固定种子打散同时间记录，通过 CUDA L-BFGS 优化。 [Survival SVM 源码](https://github.com/sebp/scikit-survival/blob/v0.25.0/sksurv/svm/survival_svm.py)

这些实现保留对应方法的核心目标或预测规则。优化器、种子和树节点处理与原 scikit-survival CPU 实现可能产生不同结果。本轮模型拟合、验证选参、复算与统一计时均通过 CUDA。传统模型的 `pipeline.pt` 包含训练折标准化和模型，神经网络的推理包大小包括 checkpoint 和预处理器。由于本轮要求 GPU-only，复杂度表的耗时使用 GPU 计时。
