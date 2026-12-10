# 03_CT生存模型对比

全部使用原 pact_v8 的 413 维 Radiomics 和训练折标准化。DeepSurv 与本文学生复用原 GPU 五折预测，沿用外层验证 C-index 选轮。传统模型使用 scikit-survival 官方 CPU 实现。Elastic-Net 的 α 仅在外层训练折内部选择，其余传统模型使用预设配置。无惩罚 CoxPH 的高维拟合出现病态矩阵，表中五折统一使用 CoxPH 岭惩罚 α=1。推理采用同一单线程 CPU，预热后逐病例计时，含标准化。模型 MB 使用模型本体序列化文件大小。线性 Survival SVM 报告系数数量。

| model                      |   train_cindex |   val_cindex |   auc_36m |   auc_60m |   val_EE |   val_EC |
|:---------------------------|---------------:|-------------:|----------:|----------:|---------:|---------:|
| CoxPH (ridge)              |         0.9298 |       0.6326 |    0.6555 |    0.6312 |   0.5318 |   0.6642 |
| Elastic-Net Cox            |         0.7666 |       0.7122 |    0.7563 |    0.7321 |   0.5918 |   0.7501 |
| Random Survival Forest     |         0.9253 |       0.7149 |    0.7604 |    0.7221 |   0.6004 |   0.7509 |
| Gradient Boosting Survival |         0.9244 |       0.7084 |    0.7473 |    0.7162 |   0.5892 |   0.7459 |
| Survival SVM               |         0.9972 |       0.6279 |    0.6533 |    0.6256 |   0.5351 |   0.6571 |
| DeepSurv                   |         0.7569 |       0.7214 |    0.7565 |    0.7399 |   0.5965 |   0.7608 |
| CT Student KD-KL           |         0.7475 |       0.7299 |    0.7682 |    0.7489 |   0.6018 |   0.7703 |

## 复杂度和 CPU 单病例推理

| model                      | complexity_type      |   units_mean |   model_MB |   inference_ms |
|:---------------------------|:---------------------|-------------:|-----------:|---------------:|
| CoxPH (ridge)              | coefficients         |     413.0000 |     0.0163 |         3.1452 |
| Elastic-Net Cox            | nonzero coefficients |      37.6000 |     0.0075 |         3.1426 |
| Random Survival Forest     | tree nodes           |    8496.0000 |    42.3689 |         6.3200 |
| Gradient Boosting Survival | tree nodes           |    1488.0000 |     0.1549 |         3.3449 |
| Survival SVM               | coefficients         |     413.0000 |     0.0107 |         3.1465 |
| DeepSurv                   | parameters           |   61313.0000 |     0.2475 |         3.3902 |
| CT Student KD-KL           | parameters           |   61313.0000 |     0.2475 |         3.3861 |
