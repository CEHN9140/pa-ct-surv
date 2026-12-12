# CT 学生正文基线

本表包括 9 个基线和 KD-KL 学生。Elastic-Net Cox 和 GBSA 使用已归档的官方固定参数结果。RSF、DeepSurv-style Cox-only 和 KD-KL 使用学生统一协议验证的结果。PC-Hazard 使用 CT 补充对比的内层选轮结果。DeepHitSingle 和三个三维 CNN 由本目录补跑。

四个补跑模型保留原实验的骨干、输入、损失和初始化。按 v8 原五折，在每个外层训练折内进行事件分层 80/20 FIT/STOP 划分，以 STOP C-index 选取最早的最佳轮次。之后重置种子，在完整外层训练折重新训练固定轮次，最后计算外层指标。DeepHitSingle 的 Radiomics 标准化和时间区间只用对应阶段训练集拟合。三维模型使用单通道 64³ ROI，Cox 批次大小 32，微批次大小 4。ResNet-18 使用公开 MedicalNet 初始化，DenseNet-121 和 MobileNetV2 随机初始化。

- 在仓库根目录运行 `python 毕业论文/CT正文基线/run.py`。补跑需要 CUDA 和原实验依赖。
- `--arm` 与 `--fold` 可指定单折。已完成的单折会自动跳过。
- `--report-only` 校验并汇总最终报告。其使用已归档的逐折数据，并通过确定性 RSF 重拟合复核旧风险预测和模型大小。
- `paired_differences.csv` 为同一外层折上 KD-KL 减去各基线的结果，差值为正表示该折学生更高。
