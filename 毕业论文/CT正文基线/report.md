# CT 学生正文对比

正文包含 9 个基线及本文 KD-KL。统一采用 v8 外层五折。两种固定参数的传统模型直接在外层训练折拟合，其余模型在训练折内选择并在完整训练折重拟合。Radiomics 路线使用 413 维特征，三维路线使用 64³ ROI。报告五折均值 ± 样本标准差。三维 ResNet-18 沿用公开 MedicalNet 权重，DenseNet-121 和 MobileNetV2 随机初始化。DeepHitSingle 和 PC-Hazard 使用 1–60 月平均累计事件概率计算 C-index，并各取 36 月、60 月累计事件概率计算相应 IPCW AUC。

| model                   | input       | selection    | train_cindex    | val_cindex      | auc_36m         | auc_60m         |
|:------------------------|:------------|:-------------|:----------------|:----------------|:----------------|:----------------|
| Elastic-Net Cox         | Radiomics   | 固定参数     | 0.9935 ± 0.0017 | 0.6340 ± 0.0256 | 0.6598 ± 0.0385 | 0.6307 ± 0.0370 |
| GBSA                    | Radiomics   | 固定参数     | 0.9244 ± 0.0071 | 0.7084 ± 0.0305 | 0.7473 ± 0.0351 | 0.7162 ± 0.0544 |
| RSF（折内调参）         | Radiomics   | 训练折内选择 | 0.8927 ± 0.0322 | 0.7262 ± 0.0334 | 0.7741 ± 0.0335 | 0.7375 ± 0.0657 |
| DeepSurv-style Cox-only | Radiomics   | 训练折内选择 | 0.7808 ± 0.0307 | 0.7065 ± 0.0203 | 0.7427 ± 0.0206 | 0.7279 ± 0.0479 |
| PC-Hazard               | Radiomics   | 训练折内选择 | 0.7579 ± 0.0117 | 0.6791 ± 0.0359 | 0.7208 ± 0.0319 | 0.7145 ± 0.0466 |
| DeepHitSingle           | Radiomics   | 训练折内选择 | 0.7940 ± 0.0053 | 0.6820 ± 0.0313 | 0.7087 ± 0.0307 | 0.6875 ± 0.0533 |
| 3D ResNet-18 + Cox      | 三维 CT ROI | 训练折内选择 | 0.7420 ± 0.0423 | 0.6704 ± 0.0232 | 0.6930 ± 0.0304 | 0.6803 ± 0.0309 |
| 3D DenseNet-121 + Cox   | 三维 CT ROI | 训练折内选择 | 0.8210 ± 0.0762 | 0.6309 ± 0.0601 | 0.6510 ± 0.0702 | 0.6420 ± 0.0584 |
| 3D MobileNetV2 + Cox    | 三维 CT ROI | 训练折内选择 | 0.9126 ± 0.0305 | 0.5968 ± 0.0326 | 0.6234 ± 0.0337 | 0.6073 ± 0.0462 |
| KD-KL（本文）           | Radiomics   | 训练折内选择 | 0.7355 ± 0.0125 | 0.7168 ± 0.0354 | 0.7540 ± 0.0287 | 0.7332 ± 0.0601 |

## 模型复杂度与存储

神经网络按参数量统计。传统模型按非零系数或节点计数。RSF 推理包大小以复现归档验证风险的同配置重拟合估算。缺项表示该产物未单独测量。

| model                   | input       | selection    | complexity_unit      |   complexity_count |   weight_mb |   package_mb |
|:------------------------|:------------|:-------------|:---------------------|-------------------:|------------:|-------------:|
| Elastic-Net Cox         | Radiomics   | 固定参数     | nonzero coefficients |           410.0000 |      —      |       0.3572 |
| GBSA                    | Radiomics   | 固定参数     | nodes                |          1488.0000 |      —      |       0.1752 |
| RSF（折内调参）         | Radiomics   | 训练折内选择 | nodes                |          6383.2000 |      —      |      32.1224 |
| DeepSurv-style Cox-only | Radiomics   | 训练折内选择 | parameters           |         61313.0000 |      0.2478 |       0.2583 |
| PC-Hazard               | Radiomics   | 训练折内选择 | parameters           |         14729.0000 |      —      |       0.0722 |
| DeepHitSingle           | Radiomics   | 训练折内选择 | parameters           |         14762.0000 |      0.0645 |       0.0727 |
| 3D ResNet-18 + Cox      | 三维 CT ROI | 训练折内选择 | parameters           |      32986689.0000 |    132.0119 |     132.0119 |
| 3D DenseNet-121 + Cox   | 三维 CT ROI | 训练折内选择 | parameters           |      11243649.0000 |     45.5904 |      45.5904 |
| 3D MobileNetV2 + Cox    | 三维 CT ROI | 训练折内选择 | parameters           |       2353601.0000 |      9.6557 |       9.6557 |
| KD-KL（本文）           | Radiomics   | 训练折内选择 | parameters           |         61313.0000 |      0.2478 |       0.2583 |

[逐折结果](fold_metrics.csv) · [完整汇总](summary.csv) · [KD-KL 逐折差值](paired_differences.csv)
