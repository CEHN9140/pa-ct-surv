# Test59：加性互补、秩4交互及Train/Val Query依赖

两组各5折GPU从头联合训练；C/D仅为已有多模态教师冻结诊断，无单模态权重初始化。

## 新增模型

|                                              |   cindex |   EE_cindex |   EC_cindex |   auc_36m |   auc_60m |   cox_loss |   delta_cindex |   spearman |   changed_pair_fraction |   pa_risk_sd |   ct_risk_sd |   interaction_sd |
|:---------------------------------------------|---------:|------------:|------------:|----------:|----------:|-----------:|---------------:|-----------:|------------------------:|-------------:|-------------:|-----------------:|
| ('additive', 'train', 'full')                | 0.845282 |    0.668093 |    0.901991 |  0.891776 |  0.882166 |   5.037662 |       0.000000 |   1.000000 |                0.000000 |     1.217554 |     0.727780 |         0.000000 |
| ('additive', 'val', 'full')                  | 0.738537 |    0.608202 |    0.779620 |  0.778917 |  0.756442 |   4.470892 |       0.000000 |   1.000000 |                0.000000 |     1.170326 |     0.728791 |         0.000000 |
| ('interaction', 'train', 'full')             | 0.859548 |    0.686683 |    0.914881 |  0.904993 |  0.895404 |   4.897670 |       0.000000 |   1.000000 |                0.000000 |     1.359443 |     0.709198 |         0.129266 |
| ('interaction', 'train', 'zero_interaction') | 0.860489 |    0.687980 |    0.915709 |  0.905332 |  0.896283 |   4.883468 |       0.000941 |   0.997470 |                0.010588 |     1.359443 |     0.709198 |         0.129266 |
| ('interaction', 'val', 'full')               | 0.739560 |    0.605007 |    0.781969 |  0.779949 |  0.758538 |   4.494955 |       0.000000 |   1.000000 |                0.000000 |     1.292203 |     0.707783 |         0.130456 |
| ('interaction', 'val', 'zero_interaction')   | 0.740675 |    0.610490 |    0.781707 |  0.781196 |  0.760806 |   4.501283 |       0.001115 |   0.996115 |                0.018808 |     1.292203 |     0.707783 |         0.130456 |

## C/D冻结干预（Train/Val分开）

|                                    |   cindex |   EE_cindex |   EC_cindex |   auc_36m |   auc_60m |   delta_cindex |   spearman |   risk_rmse |   corrected |   destroyed |   changed_pair_fraction |
|:-----------------------------------|---------:|------------:|------------:|----------:|----------:|---------------:|-----------:|------------:|------------:|------------:|------------------------:|
| ('C', 'train', 'fixed_train_mean') | 0.868131 |    0.695683 |    0.923313 |  0.912444 |  0.905830 |      -0.000660 |   0.999877 |    0.023905 |   37.000000 |   91.600000 |                0.001557 |
| ('C', 'train', 'full')             | 0.868792 |    0.697108 |    0.923728 |  0.913025 |  0.906362 |       0.000000 |   1.000000 |    0.000000 |    0.000000 |    0.000000 |                0.000000 |
| ('C', 'train', 'patient_mean')     | 0.868792 |    0.697108 |    0.923728 |  0.913025 |  0.906366 |      -0.000000 |   1.000000 |    0.000201 |    0.200000 |    0.200000 |                0.000005 |
| ('C', 'train', 'uniform')          | 0.864989 |    0.687941 |    0.921644 |  0.909826 |  0.903743 |      -0.003802 |   0.997531 |    0.126882 |  203.200000 |  517.600000 |                0.008723 |
| ('C', 'val', 'fixed_train_mean')   | 0.752761 |    0.597123 |    0.801847 |  0.793398 |  0.776060 |       0.000003 |   0.999823 |    0.020214 |    5.600000 |    5.600000 |                0.002180 |
| ('C', 'val', 'full')               | 0.752758 |    0.596312 |    0.802100 |  0.793612 |  0.776379 |       0.000000 |   1.000000 |    0.000000 |    0.000000 |    0.000000 |                0.000000 |
| ('C', 'val', 'patient_mean')       | 0.752796 |    0.596312 |    0.802150 |  0.793674 |  0.776449 |       0.000038 |   0.999998 |    0.000473 |    0.200000 |    0.000000 |                0.000038 |
| ('C', 'val', 'uniform')            | 0.753381 |    0.596329 |    0.802916 |  0.793632 |  0.775017 |       0.000623 |   0.996899 |    0.118876 |   33.400000 |   30.200000 |                0.012403 |
| ('D', 'train', 'fixed_train_mean') | 0.855177 |    0.693203 |    0.907027 |  0.898229 |  0.889014 |      -0.000241 |   0.999970 |    0.008367 |   25.400000 |   45.400000 |                0.000857 |
| ('D', 'train', 'full')             | 0.855419 |    0.693353 |    0.907298 |  0.898458 |  0.889319 |       0.000000 |   1.000000 |    0.000000 |    0.000000 |    0.000000 |                0.000000 |
| ('D', 'train', 'patient_mean')     | 0.855413 |    0.693328 |    0.907298 |  0.898452 |  0.889312 |      -0.000006 |   1.000000 |    0.000071 |    0.000000 |    0.400000 |                0.000007 |
| ('D', 'train', 'uniform')          | 0.854141 |    0.691069 |    0.906342 |  0.897295 |  0.888075 |      -0.001277 |   0.998900 |    0.060990 |  139.600000 |  245.200000 |                0.004660 |
| ('D', 'val', 'fixed_train_mean')   | 0.753605 |    0.613063 |    0.797939 |  0.797154 |  0.769942 |       0.000003 |   0.999930 |    0.007611 |    2.800000 |    2.800000 |                0.001094 |
| ('D', 'val', 'full')               | 0.753602 |    0.613196 |    0.797892 |  0.797081 |  0.769524 |       0.000000 |   1.000000 |    0.000000 |    0.000000 |    0.000000 |                0.000000 |
| ('D', 'val', 'patient_mean')       | 0.753602 |    0.613196 |    0.797892 |  0.797081 |  0.769524 |       0.000000 |   1.000000 |    0.000090 |    0.000000 |    0.000000 |                0.000000 |
| ('D', 'val', 'uniform')            | 0.754002 |    0.612097 |    0.798769 |  0.797574 |  0.770942 |       0.000400 |   0.999006 |    0.062501 |   19.000000 |   17.000000 |                0.007000 |

## 验证集固定模型患者配对区间

| contrast                | stratum   |   delta_cindex |   ci95_lower |   ci95_upper |   bootstrap | scope                                                                   |
|:------------------------|:----------|---------------:|-------------:|-------------:|------------:|:------------------------------------------------------------------------|
| interaction_zero-full   | Overall   |       0.001115 |    -0.002733 |     0.005390 |        1000 | conditional on fixed models; patient resampling within validation folds |
| interaction_zero-full   | EE        |       0.005483 |    -0.002887 |     0.014304 |        1000 | conditional on fixed models; patient resampling within validation folds |
| interaction_zero-full   | EC        |      -0.000262 |    -0.004442 |     0.004200 |        1000 | conditional on fixed models; patient resampling within validation folds |
| interaction-additive    | Overall   |       0.001022 |    -0.006019 |     0.008669 |        1000 | conditional on fixed models; patient resampling within validation folds |
| interaction-additive    | EE        |      -0.003195 |    -0.015862 |     0.010236 |        1000 | conditional on fixed models; patient resampling within validation folds |
| interaction-additive    | EC        |       0.002349 |    -0.006235 |     0.011357 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_patient_mean-full     | Overall   |       0.000038 |     0.000000 |     0.000241 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_patient_mean-full     | EE        |       0.000000 |     0.000000 |     0.000000 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_patient_mean-full     | EC        |       0.000050 |     0.000000 |     0.000311 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_fixed_train_mean-full | Overall   |       0.000003 |    -0.001039 |     0.000989 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_fixed_train_mean-full | EE        |       0.000811 |    -0.001432 |     0.003234 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_fixed_train_mean-full | EC        |      -0.000253 |    -0.001327 |     0.000874 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_uniform-full          | Overall   |       0.000623 |    -0.002725 |     0.004159 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_uniform-full          | EE        |       0.000017 |    -0.008336 |     0.008623 |        1000 | conditional on fixed models; patient resampling within validation folds |
| C_uniform-full          | EC        |       0.000817 |    -0.002402 |     0.004312 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_patient_mean-full     | Overall   |       0.000000 |     0.000000 |     0.000000 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_patient_mean-full     | EE        |       0.000000 |     0.000000 |     0.000000 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_patient_mean-full     | EC        |       0.000000 |     0.000000 |     0.000000 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_fixed_train_mean-full | Overall   |       0.000003 |    -0.000703 |     0.000706 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_fixed_train_mean-full | EE        |      -0.000132 |    -0.001986 |     0.001544 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_fixed_train_mean-full | EC        |       0.000048 |    -0.000734 |     0.000832 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_uniform-full          | Overall   |       0.000400 |    -0.001587 |     0.002552 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_uniform-full          | EE        |      -0.001099 |    -0.005095 |     0.003029 |        1000 | conditional on fixed models; patient resampling within validation folds |
| D_uniform-full          | EC        |       0.000877 |    -0.001568 |     0.003224 |        1000 | conditional on fixed models; patient resampling within validation folds |

差异方向均为名称左侧模型/干预减去右侧。zero_interaction是在已训练交互模型上移除交互项，不等于重新训练additive。Train不作独立重复统计；患者在不同训练折重复出现。训练仅融合Cox监督，未添加单模态辅助损失。

Outer Val C-index选轮，非Nested；单seed且队列已多次探索。区间条件于当前模型，不涵盖重训、选轮和多重比较。无显著收益不能证明不存在可利用交互，Q替换也有分布变化。当前乘积项未与主效应做统计正交化，不能视为可识别的纯生物学交互。
