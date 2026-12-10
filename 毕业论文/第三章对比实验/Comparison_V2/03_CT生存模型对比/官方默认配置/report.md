# 实验三 CT 生存模型对比

以下为同一 pact_v8 五折的均值。CT 学生在三维影像组中复用相同结果。

| group              | model                                   |   train_cindex |   val_cindex |   auc_36m |   auc_60m |
|:-------------------|:----------------------------------------|---------------:|-------------:|----------:|----------:|
| 传统 Radiomics     | GBSA                                    |         0.9244 |       0.7084 |    0.7473 |    0.7162 |
| 传统 Radiomics     | RSF                                     |         0.9466 |       0.7184 |    0.7651 |    0.7272 |
| 传统 Radiomics     | Elastic-Net Cox                         |         0.9935 |       0.6340 |    0.6598 |    0.6307 |
| 轻量深度 Radiomics | DeepSurv (matched to CT student)        |         0.7569 |       0.7214 |    0.7565 |    0.7399 |
| 轻量深度 Radiomics | Nnet-survival                           |         0.4459 |       0.4491 |    0.5923 |    0.5728 |
| 轻量深度 Radiomics | DeepHit                                 |         0.7763 |       0.6829 |    0.7092 |    0.6760 |
| 轻量深度 Radiomics | DeepSurv-style CT Student + Listwise KD |         0.7475 |       0.7299 |    0.7682 |    0.7489 |
| 轻量深度 Radiomics | DeepSurv (API defaults)                 |         0.7585 |       0.6910 |    0.7183 |    0.7081 |
| 三维 CT 影像       | 3D ResNet-18 + Cox                      |         0.7455 |       0.7081 |    0.7361 |    0.7186 |
| 三维 CT 影像       | 3D DenseNet-121 + Cox                   |         0.8682 |       0.6973 |    0.7256 |    0.7255 |
| 三维 CT 影像       | 3D MobileNetV2 + Cox                    |         0.8781 |       0.6261 |    0.6578 |    0.6487 |
| 三维 CT 影像       | DeepSurv-style CT Student + Listwise KD |         0.7475 |       0.7299 |    0.7682 |    0.7489 |

## 模型复杂度和推理耗时

神经网络报告可训练参数，Elastic-Net Cox 报告非零系数，树模型报告节点数。复杂度和大小均取五折平均，1 MB = 1,000,000 字节。传统模型报告含预处理器的序列化包，神经模型另报权重文件。Elastic-Net Cox 序列化包包括完整正则化路径。推理计时从准备好的 ROI 或 Radiomics 开始，不包含上游影像处理。CPU 和 GPU 耗时分别按记录设备解读。

| model                                   |   complexity_count | complexity_unit      |   weight_mb |   package_mb |   inference_ms | device   |
|:----------------------------------------|-------------------:|:---------------------|------------:|-------------:|---------------:|:---------|
| GBSA                                    |          1488.0000 | nodes                |    nan      |       0.1752 |         0.2260 | cpu      |
| RSF                                     |         12542.8000 | nodes                |    nan      |      62.1909 |         3.1550 | cpu      |
| Elastic-Net Cox                         |           410.0000 | nonzero coefficients |    nan      |       0.3572 |         0.0721 | cpu      |
| DeepSurv (matched to CT student)        |         61313.0000 | parameters           |      0.2475 |       0.2747 |         0.1557 | cuda     |
| Nnet-survival                           |          3050.0000 | parameters           |      0.0142 |       0.0225 |         0.3969 | cuda     |
| DeepHit                                 |         14762.0000 | parameters           |      0.0645 |       0.0727 |         0.5239 | cuda     |
| DeepSurv-style CT Student + Listwise KD |         61313.0000 | parameters           |      0.2475 |       0.2747 |         0.1557 | cuda     |
| DeepSurv (API defaults)                 |           414.0000 | parameters           |      0.0031 |       0.0102 |         0.0583 | cuda     |
| 3D ResNet-18 + Cox                      |      32986689.0000 | parameters           |    132.0119 |     132.0119 |         2.0281 | cuda     |
| 3D DenseNet-121 + Cox                   |      11243649.0000 | parameters           |     45.5904 |      45.5904 |        12.5835 | cuda     |
| 3D MobileNetV2 + Cox                    |       2353601.0000 | parameters           |      9.6557 |       9.6557 |         3.8761 | cuda     |
