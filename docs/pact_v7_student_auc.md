# Pact v7 Risk-set KL student AUC

Both runs use DeepSurv (413→128→64→1), student learning rate 1e-3, batch size 32, and Cox + 5 × listwise KD at temperature 1. Within each of the five v7 folds, the validation C-index selected the checkpoint used to report validation metrics. These are internal validation results.

| Teacher learning rate | Validation C-index | 36-month AUC | 60-month AUC |
| --- | ---: | ---: | ---: |
| 1e-4 | 0.7335 ± 0.0482 | 0.7684 ± 0.0551 | 0.7463 ± 0.0791 |
| 1e-3 | 0.7344 ± 0.0464 | 0.7675 ± 0.0533 | 0.7473 ± 0.0641 |

Summary values are the five-fold mean ± sample standard deviation. The retained student uses the 1e-4 teacher. The 1e-3 teacher run is a separate ablation.

## Per-fold results

| Teacher learning rate | Fold | Validation C-index | 36-month AUC | 60-month AUC |
| --- | ---: | ---: | ---: | ---: |
| 1e-4 | 0 | 0.7405 | 0.8024 | 0.7597 |
| 1e-4 | 1 | 0.7188 | 0.7571 | 0.7257 |
| 1e-4 | 2 | 0.7713 | 0.7973 | 0.7894 |
| 1e-4 | 3 | 0.7782 | 0.8085 | 0.8330 |
| 1e-4 | 4 | 0.6587 | 0.6767 | 0.6236 |
| 1e-3 | 0 | 0.7316 | 0.7903 | 0.7479 |
| 1e-3 | 1 | 0.7152 | 0.7546 | 0.7273 |
| 1e-3 | 2 | 0.7802 | 0.8043 | 0.7930 |
| 1e-3 | 3 | 0.7765 | 0.8083 | 0.8165 |
| 1e-3 | 4 | 0.6683 | 0.6799 | 0.6518 |

The local archive paths below identify the source runs. Each contains the original configuration and fold metrics.

- `results/pact_v7/ct_student_radiomics/radiomics_class_pal20_deepsurv_listwise_kd5_t1_lr1e-3/metrics.csv`
- `results/pact_v7/ct_student_radiomics/radiomics_class_pal20_teacherlr1e-3_deepsurv_listwise_kd5_t1_lr1e-3/metrics.csv`
