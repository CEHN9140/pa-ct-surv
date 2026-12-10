# 实验三扩展对比

沿用毕业论文原版 CT KD-KL 学生及 v8 五折（721 例、251 个 DFS 事件）。复用 Comparison V2 中的 Elastic-Net Cox、RSF、GBSA、DeepSurv 和学生。传统模型沿用各自公开估计器的结构及 V2 已选的超参数。DeepSurv 的隐藏层由其官方 API 配置，沿用论文现有的 413→128→64→1，保留与学生同架构的 Cox 对照。

| 模型 | 官方结构及任务适配 |
| --- | --- |
| [Nnet-survival](https://github.com/MGensheimer/nnet-survival/blob/master/support_study.py) | 原作者 SUPPORT flexible 示例的单隐层 7 单元、ReLU、19 个条件生存输出。输入改为 413 维，原示例时间节点换算为月。 |
| [DeepHitSingle](https://github.com/havakv/pycox/blob/master/examples/deephit.ipynb) | pycox 单事件示例的双隐层 32×32、ReLU、BatchNorm、Dropout 0.1、10 个时间节点。输入改为 413 维，节点从训练折确定，损失参数 α=0.2、σ=0.1。 |
| [MedicalNet ResNet-18](https://github.com/Tencent/MedicalNet/blob/master/models/resnet.py) | 复用 MedicalNet ResNet-18 骨干及公开权重，用全局平均池化及单层线性 Cox 读出适配 DFS。本轮重新训练，历史结果对应额外的 512→256→1 风险头。 |
| [MONAI DenseNet-121](https://github.com/Project-MONAI/MONAI/blob/dev/monai/networks/nets/densenet.py) | 直接调用 DenseNet121 三维默认结构，单通道、单输出，随机初始化。 |
| [Efficient-3DCNNs MobileNetV2](https://github.com/okankop/Efficient-3DCNNs/blob/master/models/mobilenetv2.py) | 默认宽度 1.0、原倒残差块及步幅、Dropout 0.2，输入和输出分别调为单通道和单风险，随机初始化。 |

新增模型统一沿用论文的 Adam、学习率 1e-4、权重衰减 5e-4、批次 32、种子 123、最多 30 轮、早停耐心 10、外层验证 C-index 选轮。三维图像使用相同的 64³ 肿瘤中心 ROI，分成 4 例小批次前向并累计到同一个 Cox 风险集。影像训练在支持的 GPU 上采用 BF16 混合精度，评价使用 FP32。医学影像任务的输出层适配为单风险读出，表格中的结构保留所列公开实现的宽度和模块配置。

Radiomics 标准化只拟合训练折。离散时间模型用前 60 个月平均累计事件概率计算全局 C-index，在 36 月和 60 月用对应的事件概率计算 IPCW AUC。风险输出与模型权重回放核对后生成逐折标记。外层验证选轮与已有论文协议一致，结果用于探索性比较。

复杂度表报告权重和推理包大小及 GPU 单病例推理时间。计时从已准备好的 ROI 或 Radiomics 输入开始，包含 Radiomics 标准化和网络前向。ROI 构建及 Radiomics 提取属于上游步骤，这些时间没有纳入模型推理计时。
