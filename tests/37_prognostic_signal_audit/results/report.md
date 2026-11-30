# Prognostic signal and teacher-quality diagnostics

All jobs completed. Same saved v8 cohort, single seed123, validation-selected student/low-capacity epochs; repeated cohort exploration limits confirmation.

## Low-capacity pathology and teacher-target student comparisons

| condition | train_cindex | val_cindex | auc_36m | auc_60m |
|---|---|---|---|---|
| insample_listwise_kd | 0.7428 | 0.7194 | 0.7568 | 0.7379 |
| insample_mse | 0.7441 | 0.7224 | 0.7606 | 0.7396 |
| meanpool_linear | 0.7616 | 0.7316 | 0.7677 | 0.7509 |
| meanpool_mlp | 0.8494 | 0.7422 | 0.7854 | 0.7625 |
| oof_listwise_kd | 0.7334 | 0.7217 | 0.7583 | 0.7409 |
| oof_mse | 0.7323 | 0.7243 | 0.7626 | 0.7420 |
| reference_EAGLE_ABMIL | 0.8232 | 0.7431 | 0.7858 | 0.7596 |

## Early/late pair transitions

| split | early_epoch | late_epoch | pair_type | n_pairs | early_c | late_c | corrected | destroyed | net_credit | early_ties | late_ties |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0 | 1 | EC | 62559.4000 | 0.5080 | 0.7808 | 22771.2000 | 5705.8000 | 17065.4000 | 0.0000 | 0.0000 |
| train | 0 | 1 | EE | 20023.0000 | 0.5095 | 0.5961 | 4339.8000 | 2605.2000 | 1734.6000 | 0.0000 | 0.0000 |
| train | 0 | 1 | EE_gap24 | 9389.4000 | 0.5099 | 0.6361 | 2270.8000 | 1085.4000 | 1185.4000 | 0.0000 | 0.0000 |
| train | 0 | 1 | all | 82582.4000 | 0.5084 | 0.7360 | 27111.0000 | 8311.0000 | 18800.0000 | 0.0000 | 0.0000 |
| train | 1 | 5 | EC | 62559.4000 | 0.7808 | 0.8610 | 6219.0000 | 1199.6000 | 5019.4000 | 0.0000 | 0.0000 |
| train | 1 | 5 | EE | 20023.0000 | 0.5961 | 0.6343 | 2529.8000 | 1766.2000 | 763.6000 | 0.0000 | 0.0000 |
| train | 1 | 5 | EE_gap24 | 9389.4000 | 0.6361 | 0.7016 | 1251.8000 | 637.0000 | 614.8000 | 0.0000 | 0.0000 |
| train | 1 | 5 | all | 82582.4000 | 0.7360 | 0.8061 | 8748.8000 | 2965.8000 | 5783.0000 | 0.0000 | 0.0000 |
| train | 5 | 10 | EC | 62559.4000 | 0.8610 | 0.9204 | 4121.6000 | 406.8000 | 3714.8000 | 0.0000 | 0.0000 |
| train | 5 | 10 | EE | 20023.0000 | 0.6343 | 0.6607 | 1680.8000 | 1152.2000 | 528.6000 | 0.0000 | 0.0000 |
| train | 5 | 10 | EE_gap24 | 9389.4000 | 0.7016 | 0.7518 | 832.4000 | 361.2000 | 471.2000 | 0.0000 | 0.0000 |
| train | 5 | 10 | all | 82582.4000 | 0.8061 | 0.8574 | 5802.4000 | 1559.0000 | 4243.4000 | 0.0000 | 0.0000 |
| train | 10 | 30 | EC | 62559.4000 | 0.9204 | 0.9972 | 4852.0000 | 45.8000 | 4806.2000 | 0.0000 | 0.0000 |
| train | 10 | 30 | EE | 20023.0000 | 0.6607 | 0.8833 | 5340.6000 | 885.4000 | 4455.2000 | 0.0000 | 0.0000 |
| train | 10 | 30 | EE_gap24 | 9389.4000 | 0.7518 | 0.9800 | 2212.2000 | 69.6000 | 2142.6000 | 0.0000 | 0.0000 |
| train | 10 | 30 | all | 82582.4000 | 0.8574 | 0.9696 | 10192.6000 | 931.2000 | 9261.4000 | 0.0000 | 0.0000 |
| val | 0 | 1 | EC | 3911.2000 | 0.5053 | 0.7594 | 1387.0000 | 391.0000 | 996.0000 | 0.0000 | 0.0000 |
| val | 0 | 1 | EE | 1233.4000 | 0.5082 | 0.5880 | 266.0000 | 167.8000 | 98.2000 | 0.0000 | 0.0000 |
| val | 0 | 1 | EE_gap24 | 584.4000 | 0.5073 | 0.6301 | 140.6000 | 69.0000 | 71.6000 | 0.0000 | 0.0000 |
| val | 0 | 1 | all | 5144.6000 | 0.5060 | 0.7184 | 1653.0000 | 558.8000 | 1094.2000 | 0.0000 | 0.0000 |
| val | 1 | 5 | EC | 3911.2000 | 0.7594 | 0.7895 | 282.2000 | 164.0000 | 118.2000 | 0.0000 | 0.0000 |
| val | 1 | 5 | EE | 1233.4000 | 0.5880 | 0.5863 | 122.2000 | 124.6000 | -2.4000 | 0.0000 | 0.0000 |
| val | 1 | 5 | EE_gap24 | 584.4000 | 0.6301 | 0.6311 | 57.6000 | 57.0000 | 0.6000 | 0.0000 | 0.0000 |
| val | 1 | 5 | all | 5144.6000 | 0.7184 | 0.7407 | 404.4000 | 288.6000 | 115.8000 | 0.0000 | 0.0000 |
| val | 5 | 10 | EC | 3911.2000 | 0.7895 | 0.7811 | 120.8000 | 153.6000 | -32.8000 | 0.0000 | 0.0000 |
| val | 5 | 10 | EE | 1233.4000 | 0.5863 | 0.5664 | 60.2000 | 85.0000 | -24.8000 | 0.0000 | 0.0000 |
| val | 5 | 10 | EE_gap24 | 584.4000 | 0.6311 | 0.6046 | 23.6000 | 39.2000 | -15.6000 | 0.0000 | 0.0000 |
| val | 5 | 10 | all | 5144.6000 | 0.7407 | 0.7296 | 181.0000 | 238.6000 | -57.6000 | 0.0000 | 0.0000 |
| val | 10 | 30 | EC | 3911.2000 | 0.7811 | 0.7349 | 167.2000 | 348.0000 | -180.8000 | 0.0000 | 0.0000 |
| val | 10 | 30 | EE | 1233.4000 | 0.5664 | 0.5559 | 91.6000 | 104.8000 | -13.2000 | 0.0000 | 0.0000 |
| val | 10 | 30 | EE_gap24 | 584.4000 | 0.6046 | 0.5761 | 37.2000 | 53.8000 | -16.6000 | 0.0000 | 0.0000 |
| val | 10 | 30 | all | 5144.6000 | 0.7296 | 0.6919 | 258.8000 | 452.8000 | -194.0000 | 0.0000 | 0.0000 |

Pairs are dependent through shared patients. Corrections/destructions count strict wrong↔correct; tied-score changes are included in net credit but not forced into these categories. This analysis describes risk relationships, not specific tissue biology.

## PA/CT complementarity

| pair_type | n_pairs | pa_c | ct_c | fixed_fusion_c | both_correct | both_wrong | ct_correct_pa_wrong | pa_correct_ct_wrong | oracle_union_credit | pa_ties | ct_ties |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EC | 3911.2000 | 0.7918 | 0.7604 | 0.8044 | 2572.8000 | 414.8000 | 398.8000 | 524.8000 | 0.8941 | 0.0000 | 0.0000 |
| EE | 1233.4000 | 0.5888 | 0.5850 | 0.6063 | 510.0000 | 294.6000 | 212.6000 | 216.2000 | 0.7607 | 0.0000 | 0.0000 |
| EE_gap24 | 584.4000 | 0.6333 | 0.6419 | 0.6670 | 274.4000 | 113.0000 | 101.2000 | 95.8000 | 0.8061 | 0.0000 | 0.0000 |
| all | 5144.6000 | 0.7431 | 0.7184 | 0.7569 | 3082.8000 | 709.4000 | 611.4000 | 741.0000 | 0.8621 | 0.0000 | 0.0000 |

| fold | pa_cindex | ct_cindex | fusion_cindex |
|---|---|---|---|
| 0.0000 | 0.7359 | 0.7471 | 0.7698 |
| 1.0000 | 0.7678 | 0.7187 | 0.7760 |
| 2.0000 | 0.7253 | 0.7291 | 0.7468 |
| 3.0000 | 0.7773 | 0.7248 | 0.7773 |
| 4.0000 | 0.7095 | 0.6724 | 0.7148 |

Fusion is fixed equal-weight standardized risk, with calibration from each model training predictions. No fusion coefficients were learned. Unimodal checkpoints were validation selected; pair union is an unattainable oracle diagnostic and cannot be called a model upper bound. Complementarity of current predictors does not prove information absent from raw WSI.

## Teacher target quality

| source | cindex | ee_c | ec_c | risk_sd | entropy_T1 | entropy_T8 |
|---|---|---|---|---|---|---|
| insample | 0.8204 | 0.6463 | 0.8761 | 0.9933 | 0.8687 | 0.9979 |
| oof | 0.7302 | 0.6016 | 0.7713 | 0.9653 | 0.8637 | 0.9977 |
| original_raw_teacher | 0.8476 | nan | nan | 1.5673 | 0.7474 | 0.9949 |

| fold | cindex |
|---|---|
| 0.0000 | 0.7410 |
| 1.0000 | 0.7699 |
| 2.0000 | 0.7432 |
| 3.0000 | 0.7538 |
| 4.0000 | 0.6940 |

OOF teachers exclude HELD patients from fitting and STOP-based epoch selection. Both target sources use one of the same three inner teachers per patient and corresponding refit-training-only calibration. In-sample targets use a teacher that trained on that patient; OOF uses one that did not. This contrasts target reliability at matched teacher training size; it does not isolate every source of teacher error or prove which knowledge is CT-recoverable. Original raw teacher target entropy is separately reported.

OOF minus matched in-sample mse: mean delta C=+0.0020, positive folds=3/5. This is an exploratory point estimate, not a significance claim.

OOF minus matched in-sample listwise_kd: mean delta C=+0.0023, positive folds=3/5. This is an exploratory point estimate, not a significance claim.

## Boundaries

No new feature-alignment loss, backbone, patient labels, or folds were introduced. Low-capacity comparisons cannot prove representation information limits. Teacher targets were calibrated so these students should not be treated as exact replicas of earlier raw-target distillation. The same outer validation remains involved in downstream student selection; no independent test performance is claimed.
