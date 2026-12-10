# 第三章对比实验

三组依次执行。模态表复算四个基础模型，融合组在 GPU 并行训练，传统 CT 组调用官方 CPU 实现并行拟合。CT 神经模型复用原 GPU 五折结果。统一在单线程 CPU 测量单病例推理。

- [实验一 · 模态输入对比](01_模态输入对比/report.md)
- [实验二 · 融合策略对比](02_融合策略对比/report.md)
- [实验三 · CT 生存模型与复杂度对比](03_CT生存模型对比/report.md)

## 实现来源

- Feature Concatenation、Gated Fusion、Bilinear Fusion 复用项目融合层或接口。Bilinear 参考 PathomicFusion 的外积交互，采用 16 维投影以匹配接入公共风险头的宽度。 [PathomicFusion 源码](https://github.com/mahmoodlab/PathomicFusion/blob/master/networks.py)
- Self-Attention、Co-Attention 和病理引导 CT 的 Cross-Attention 均使用 PyTorch MultiheadAttention。协同注意力使用两个方向，借鉴跨模态交互，在本任务统一使用 Cox。 [PyTorch 实现](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) · [MCAT 源码](https://github.com/mahmoodlab/MCAT)
- CoxPH、Elastic-Net Cox、RSF、GBSA、线性 Survival SVM 直接调用 scikit-survival 0.25 环境中的估计器。 [scikit-survival 源码](https://github.com/sebp/scikit-survival)
- CT 神经基线和经典 KD-KL 学生复用项目的 DeepSurv 风险 MLP。 [DeepSurv 源码](https://github.com/jaredleekatzman/DeepSurv)
