# EE supervision, adaptive fusion and temperature diagnostics

Completed all50 new model folds on saved v8 data. Single seed123; each validation fold selects epoch and this cohort has been repeatedly explored. Changes are exploratory, not independent confirmation.

## Matched predictions

| arm | train_cindex | val_cindex | auc_36m | auc_60m | train_EE | train_EC | train_EE_gap24 | val_EE | val_EC | val_EE_gap24 |
|---|---|---|---|---|---|---|---|---|---|---|
| kd_t0.5 | 0.7266 | 0.7230 | 0.7539 | 0.7463 | 0.5786 | 0.7740 | 0.6289 | 0.5790 | 0.7684 | 0.6273 |
| kd_t1 | 0.7330 | 0.7268 | 0.7581 | 0.7497 | 0.5811 | 0.7817 | 0.6336 | 0.5870 | 0.7708 | 0.6412 |
| kd_t2 | 0.7506 | 0.7286 | 0.7667 | 0.7506 | 0.5907 | 0.8017 | 0.6454 | 0.5944 | 0.7708 | 0.6535 |
| kd_t4 | 0.7476 | 0.7286 | 0.7649 | 0.7503 | 0.5947 | 0.7965 | 0.6496 | 0.5999 | 0.7691 | 0.6607 |
| kd_t8 | 0.7499 | 0.7289 | 0.7665 | 0.7500 | 0.5976 | 0.7987 | 0.6547 | 0.6026 | 0.7687 | 0.6655 |
| pa_ee0 | 0.8162 | 0.7439 | 0.7897 | 0.7572 | 0.6329 | 0.8749 | 0.7057 | 0.5971 | 0.7902 | 0.6484 |
| pa_ee0.1 | 0.8126 | 0.7439 | 0.7880 | 0.7547 | 0.6384 | 0.8684 | 0.7099 | 0.6047 | 0.7878 | 0.6513 |
| pa_ee1 | 0.8169 | 0.7405 | 0.7840 | 0.7510 | 0.6777 | 0.8615 | 0.7631 | 0.6031 | 0.7838 | 0.6461 |
| teacher_adaptive | 0.8119 | 0.7450 | 0.7912 | 0.7596 | 0.6510 | 0.8634 | 0.7215 | 0.6020 | 0.7901 | 0.6629 |
| teacher_equal | 0.8112 | 0.7452 | 0.7909 | 0.7599 | 0.6498 | 0.8628 | 0.7204 | 0.6025 | 0.7902 | 0.6632 |
EE weight0.1 minus Cox: delta overall C=+0.0000; delta EE=+0.0076; delta EC=-0.0024.

EE weight1 minus Cox: delta overall C=-0.0034; delta EE=+0.0060; delta EC=-0.0063.

Adaptive minus jointly trained equal weighting: delta C=-0.0002.

Historical fixed fusion of independently trained unimodal risks: C=0.7569. This is a comparison baseline only. New teachers never initialize from these unimodal checkpoints.

## Temperature entropy and gradient measurements

| arm | temperature | teacher_entropy | risk_set_size | cox | kd | kd_parameter_grad | cox_parameter_grad | kd_risk_grad | cox_risk_grad | weighted_kd_to_cox_grad |
|---|---|---|---|---|---|---|---|---|---|---|
| kd_t0.5 | 0.5000 | 0.5155 | 23.4063 | 2.9714 | 0.3752 | 5.2689 | 8.3052 | 0.2042 | 0.3348 | 6.3306 |
| kd_t1 | 1.0000 | 0.7465 | 23.4005 | 2.9597 | 0.5955 | 6.1504 | 8.5877 | 0.2360 | 0.3420 | 7.1411 |
| kd_t2 | 2.0000 | 0.9170 | 23.3870 | 2.9376 | 0.6920 | 5.7538 | 8.7079 | 0.2264 | 0.3454 | 6.5622 |
| kd_t4 | 4.0000 | 0.9792 | 23.3920 | 2.9523 | 0.6915 | 5.3993 | 9.0064 | 0.2135 | 0.3502 | 5.9452 |
| kd_t8 | 8.0000 | 0.9950 | 23.3915 | 2.9565 | 0.6564 | 5.1505 | 9.1322 | 0.2041 | 0.3521 | 5.6056 |

These are actual training-update gradients before the final combined backward, unweighted KD norms and a separately reported10x-weighted KD/Cox norm ratio. Autograd diagnostics do not modify gradients or consume forward randomness (tested). T² is retained. Gradients and entropy are averaged over each selected run trajectory, whose lengths differ through early stopping; they do not alone establish a causal temperature mechanism. Near-uniform probabilities do not imply loss of all information under T² scaling.

## Gate behavior

| arm | fold | mean | sd | p10 | p90 |
|---|---|---|---|---|---|
| teacher_equal | 0 | 0.5000 | 0.0000 | 0.5000 | 0.5000 |
| teacher_equal | 1 | 0.5000 | 0.0000 | 0.5000 | 0.5000 |
| teacher_equal | 2 | 0.5000 | 0.0000 | 0.5000 | 0.5000 |
| teacher_equal | 3 | 0.5000 | 0.0000 | 0.5000 | 0.5000 |
| teacher_equal | 4 | 0.5000 | 0.0000 | 0.5000 | 0.5000 |
| teacher_adaptive | 0 | 0.4947 | 0.0006 | 0.4939 | 0.4953 |
| teacher_adaptive | 1 | 0.4921 | 0.0008 | 0.4912 | 0.4930 |
| teacher_adaptive | 2 | 0.4871 | 0.0024 | 0.4843 | 0.4895 |
| teacher_adaptive | 3 | 0.4939 | 0.0005 | 0.4933 | 0.4945 |
| teacher_adaptive | 4 | 0.4150 | 0.0162 | 0.3931 | 0.4358 |

Gate is the CT-guided risk coefficient. It is not calibrated modality reliability or a biological explanation. Branch risk offset/scale can affect its interpretation. Both branches and attention train jointly with fused Cox only. Fixed/adaptive models share initial weights and initial gate0.5.

## Scope and interpretation

EE ranking loss averages softplus(r_later-r_earlier) over strictly ordered event/event pairs in the current32-patient Cox group; same-time event pairs and censored patients are excluded from this auxiliary term. No-event/no-EE groups receive zero auxiliary loss. Batch EEGroups remain patient-dependent and do not provide independent pair supervision. Training/validation diagnostic loss in the PA trainer includes Cox+weightedEE; final reported loss uses Cox and model selection always uses C-index. Improvements can support a useful training change but do not prove Cox alone is the root cause or UNI feature information limits.

Adaptive teacher retains pathology queries and CT K/V, using guided CT risk and pathology risk with patient-dependent weights instead of final feature concatenation. This changes the prediction head relative to the historical teacher; the within-suite equal-weight teacher is the matched comparison. No alignment losses or project unimodal initialization.
