# Raw/PCA pathology aggregation controls

Ten new training fits completed on the saved v8 five folds; original learned-projection risks are reused unchanged from test35. Same721 patients/251 events, raw EAGLE Top25 Virchow2 CLS1280, seed123, fixed30epochs, no early stopping.

## Epoch5 and fixed epoch30

| arm                |   epoch | split   |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:-------------------|--------:|:--------|---------:|-------:|-------:|----------:|----------:|
| fixed_pca          |       5 | train   |   0.7887 | 0.6081 | 0.8465 |    0.8308 |    0.8232 |
| fixed_pca          |       5 | val     |   0.7212 | 0.5807 | 0.7655 |    0.7542 |    0.7396 |
| fixed_pca          |      30 | train   |   0.9192 | 0.7379 | 0.9772 |    0.9613 |    0.9650 |
| fixed_pca          |      30 | val     |   0.7232 | 0.5659 | 0.7729 |    0.7620 |    0.7483 |
| learned_projection |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| learned_projection |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| learned_projection |      30 | train   |   0.9696 | 0.8833 | 0.9972 |    0.9934 |    0.9933 |
| learned_projection |      30 | val     |   0.6919 | 0.5559 | 0.7349 |    0.7195 |    0.7081 |
| raw_direct         |       5 | train   |   0.7845 | 0.6243 | 0.8357 |    0.8313 |    0.8120 |
| raw_direct         |       5 | val     |   0.7331 | 0.5943 | 0.7768 |    0.7757 |    0.7489 |
| raw_direct         |      30 | train   |   0.8891 | 0.6953 | 0.9512 |    0.9374 |    0.9368 |
| raw_direct         |      30 | val     |   0.7173 | 0.5603 | 0.7668 |    0.7539 |    0.7372 |

## Conditional paired endpoint differences

| model      | reference          |   delta |   lower |   upper |   positive_folds |
|:-----------|:-------------------|--------:|--------:|--------:|-----------------:|
| raw_direct | learned_projection |  0.0254 |  0.0080 |  0.0420 |                5 |
| fixed_pca  | learned_projection |  0.0313 |  0.0087 |  0.0535 |                4 |
| raw_direct | fixed_pca          | -0.0059 | -0.0221 |  0.0119 |                1 |

## Capacity and projection controls

| arm        |   total_trainable |   downstream_trainable |   reference_downstream |
|:-----------|------------------:|-----------------------:|-----------------------:|
| raw_direct |            196148 |                 196148 |                 197378 |
| fixed_pca  |            197378 |                 197378 |                 197378 |

Raw1280 uses Attention hidden51 and post hidden102 to match downstream parameter budget within1%; its head is therefore not identical to the512-dimensional models. Fixed PCA uses Attention hidden128/post256, identical downstream architecture/initial weights to the original learned projection. PCA fits training patients only,512 components, centered, unwhitened, randomized SVD seed123. No feature Z-score or L2 normalization, no ReLU after PCA. The learned baseline retains its Linear/ReLU projection. Thus coordinate systems, activation distributions and optimization differ as well as projection trainability. All methods have the same patient-order/risk-set schedule; different tensor widths consume different dropout masks despite the common seed.

## Interpretation limits

Compare both late degradation and absolute discrimination at early epochs. Better epoch30 performance does not establish improvement over early stopping or an information upper bound. PCA explained variance is input variance, not DFS information retained. A negative result cannot prove the raw features lack additional prognosis information. One seed, repeatedly explored cohort and multiple nominal comparisons; patient bootstrap excludes training and selection uncertainty. No PCA-adapter/D condition or teacher/student method is selected or trained here; main-flow files stay unchanged.
