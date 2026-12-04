# 教师CT信息路径匹配对照

所有新增训练在GPU；A/B新初始化，C/D为严格匹配的既有GPU模型，没有单模态权重初始化。

| variant   |   train_cindex_mean |   train_cindex_std |   val_cindex_mean |   val_cindex_std |   auc_36m_mean |   auc_36m_std |   auc_60m_mean |   auc_60m_std |   val_EE_cindex_mean |   val_EE_cindex_std |   val_EC_cindex_mean |   val_EC_cindex_std |   gap_mean |   gap_std |
|:----------|--------------------:|-------------------:|------------------:|-----------------:|---------------:|--------------:|---------------:|--------------:|---------------------:|--------------------:|---------------------:|--------------------:|-----------:|----------:|
| A         |             0.81255 |            0.05472 |           0.74561 |          0.02301 |        0.78139 |       0.02587 |        0.76470 |       0.05787 |              0.59988 |             0.04903 |              0.79152 |             0.04190 |    0.06694 |   0.07164 |
| B         |             0.86344 |            0.04929 |           0.75561 |          0.01870 |        0.80062 |       0.02351 |        0.77397 |       0.06243 |              0.60442 |             0.03592 |              0.80331 |             0.03191 |    0.10783 |   0.05938 |
| C         |             0.86879 |            0.06168 |           0.75276 |          0.02246 |        0.79361 |       0.02642 |        0.77638 |       0.06109 |              0.59631 |             0.05284 |              0.80210 |             0.03796 |    0.11603 |   0.08235 |
| D         |             0.85542 |            0.06440 |           0.75360 |          0.01982 |        0.79708 |       0.02381 |        0.76952 |       0.05394 |              0.61320 |             0.04363 |              0.79789 |             0.03404 |    0.10182 |   0.08297 |

相邻结构差异与冻结均匀干预

| contrast         | stratum   |   delta_cindex |   ci95_lower |   ci95_upper |   bootstrap | unit                                                              |
|:-----------------|:----------|---------------:|-------------:|-------------:|------------:|:------------------------------------------------------------------|
| B-A              | Overall   |        0.01000 |     -0.00556 |      0.02485 |        1000 | patients resampled within each outer fold; same fixed predictions |
| C-B              | Overall   |       -0.00285 |     -0.01442 |      0.00972 |        1000 | patients resampled within each outer fold; same fixed predictions |
| D-C              | Overall   |        0.00084 |     -0.01167 |      0.01376 |        1000 | patients resampled within each outer fold; same fixed predictions |
| C_uniform-C_full | Overall   |        0.00062 |     -0.00267 |      0.00415 |        1000 | patients resampled within each outer fold; same fixed predictions |
| D_uniform-D_full | Overall   |        0.00040 |     -0.00162 |      0.00264 |        1000 | patients resampled within each outer fold; same fixed predictions |
| B-A              | EE        |        0.00454 |     -0.02304 |      0.03381 |        1000 | patients resampled within each outer fold; same fixed predictions |
| C-B              | EE        |       -0.00810 |     -0.02862 |      0.01146 |        1000 | patients resampled within each outer fold; same fixed predictions |
| D-C              | EE        |        0.01688 |     -0.00151 |      0.03831 |        1000 | patients resampled within each outer fold; same fixed predictions |
| C_uniform-C_full | EE        |        0.00002 |     -0.00881 |      0.00963 |        1000 | patients resampled within each outer fold; same fixed predictions |
| D_uniform-D_full | EE        |       -0.00110 |     -0.00483 |      0.00271 |        1000 | patients resampled within each outer fold; same fixed predictions |
| B-A              | EC        |        0.01179 |     -0.00716 |      0.02946 |        1000 | patients resampled within each outer fold; same fixed predictions |
| C-B              | EC        |       -0.00121 |     -0.01483 |      0.01336 |        1000 | patients resampled within each outer fold; same fixed predictions |
| D-C              | EC        |       -0.00421 |     -0.01860 |      0.01056 |        1000 | patients resampled within each outer fold; same fixed predictions |
| C_uniform-C_full | EC        |        0.00082 |     -0.00247 |      0.00412 |        1000 | patients resampled within each outer fold; same fixed predictions |
| D_uniform-D_full | EC        |        0.00088 |     -0.00147 |      0.00346 |        1000 | patients resampled within each outer fold; same fixed predictions |

注意力诊断（各fold均值）

| variant   |   within_patient_query_cosine |   between_patient_effective_cosine_mean |   between_patient_effective_cosine_median |   effective_ct_entropy |   effective_ct_weight_sd_mean |   full_uniform_spearman |   risk_change_rmse |   pool_reconstruction_max_abs_error |   checkpoint_replay_max_abs_error |
|:----------|------------------------------:|----------------------------------------:|------------------------------------------:|-----------------------:|------------------------------:|------------------------:|-------------------:|------------------------------------:|----------------------------------:|
| C         |                      0.999565 |                                0.975245 |                                  0.984690 |               0.992521 |                      0.020257 |                0.996899 |           0.118876 |                            0.000000 |                          0.000001 |
| D         |                      0.999859 |                                0.995005 |                                  0.996711 |               0.997464 |                      0.008476 |                0.999006 |           0.062501 |                            0.000000 |                          0.000001 |

均匀干预验证结果

|                  |   val_cindex |   auc_36m |   auc_60m |   val_EE_cindex |   val_EC_cindex |
|:-----------------|-------------:|----------:|----------:|----------------:|----------------:|
| ('C', 'full')    |      0.75276 |   0.79361 |   0.77638 |         0.59631 |         0.80210 |
| ('C', 'uniform') |      0.75338 |   0.79363 |   0.77502 |         0.59633 |         0.80292 |
| ('D', 'full')    |      0.75360 |   0.79708 |   0.76952 |         0.61320 |         0.79789 |
| ('D', 'uniform') |      0.75400 |   0.79757 |   0.77094 |         0.61210 |         0.79877 |

Query替换冻结检查

| variant   | mode             |   val_cindex |   val_EE_cindex |   val_EC_cindex |   spearman_vs_full |   auc_36m |   auc_60m |
|:----------|:-----------------|-------------:|----------------:|----------------:|-------------------:|----------:|----------:|
| C         | fixed_train_mean |      0.75276 |         0.59712 |         0.80185 |            0.99982 |   0.79340 |   0.77606 |
| C         | full             |      0.75276 |         0.59631 |         0.80210 |            1.00000 |   0.79361 |   0.77638 |
| C         | patient_mean     |      0.75280 |         0.59631 |         0.80215 |            1.00000 |   0.79367 |   0.77645 |
| D         | fixed_train_mean |      0.75360 |         0.61306 |         0.79794 |            0.99993 |   0.79715 |   0.76994 |
| D         | full             |      0.75360 |         0.61320 |         0.79789 |            1.00000 |   0.79708 |   0.76952 |
| D         | patient_mean     |      0.75360 |         0.61320 |         0.79789 |            1.00000 |   0.79708 |   0.76952 |
患者内平均Query保留该患者全局病理表示但移除Patch间Query差异；固定训练集平均Query仅在Outer Train计算，并只替换MHA的Q，独立病理分支与患者自身CT的K/V均保持不变。Query平均也会改变模长和分布，因此仍是诊断性扰动，不能把效果完全归因于病理身份。


A/B保留共同V和输出仿射映射，融合头及PA初始化严格相同。C还包含Q/K、Query投影、learned Pool及Attention Dropout，因此C−B包含这些机制的整体变化，不是单个注意力权重的纯因果效应。冻结均匀干预保留同一模型权重，只替换CT读出；其分布变化同样限制解释。

名义bootstrap区间条件于已训练模型，未覆盖重训、外层选轮、既往探索及多重比较；各模型都按Outer Val C-index选轮，不是Nested CV。结果只能支持或削弱特定机制假设，不能仅凭未观察到差异排除互补信息，也不能宣称发现根因。
