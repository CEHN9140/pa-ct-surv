# 实验三官方默认配置复跑

沿用毕业论文的 v8 五折、413 维 Radiomics、训练折标准化及原版 CT KD-KL 学生。每折拟合后计算训练和验证 C-index、EE/EC 及 36 月、60 月 AUC。

- Elastic-Net Cox 使用 scikit-survival 的 CoxnetSurvivalAnalysis()，沿用默认 l1_ratio=0.5 和自动正则路径。风险通过默认 predict() 计算，逐折记录所用末端 alpha。
- RSF 使用 scikit-survival 官方默认 100 棵树、sqrt 特征抽样、最小叶节点 3。GBSA 使用默认 Cox 损失、100 棵树、深度 3、学习率 0.1。随机模型固定 random_state=123，便于复现。
- 以上三个传统基线使用用户允许的 CPU 官方实现。
- DeepSurv API 默认无隐藏层、无 Dropout、无 BatchNorm，单层线性输出。结构和 500 轮 Nesterov 训练默认值来自原作者源码。使用 PyTorch 在 GPU 上实现，学习率是官方 API 必填项，采用论文的 1e-4。全训练折计算 Cox，随访时点并列采用 Breslow。
- 保留与学生同架构的原 DeepSurv 作为蒸馏对照。上轮已按官方网络或示例适配的 Nnet-survival、DeepHitSingle 和三维影像模型继续引用原结果。

推理时间按每行记录的设备报告，CPU 与 GPU 延迟应按各自部署场景解读。计时包含 Radiomics 标准化及模型推理，输入准备好后开始。

[scikit-survival](https://scikit-survival.readthedocs.io/en/v0.25.0/api/index.html) · [DeepSurv 源码](https://github.com/jaredleekatzman/DeepSurv/blob/master/deepsurv/deep_surv.py)
