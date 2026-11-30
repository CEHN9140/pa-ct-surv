# Joint training preservation and teacher-source transfer

All studies completed. The user explicitly authorized C/D only as diagnostic controls. joint_warm_initial/C/D use unimodal weights newly trained within each outer training fold; their epoch budgets use internal FIT/STOP only, not outer validation. These diagnostic warm-start arms are not the proposed method. All other teacher/student runs initialize anew.

## Prediction results

| arm | train_cindex | val_cindex | auc_36m | auc_60m | val_EE | val_EC |
|---|---|---|---|---|---|---|
| average_kl | 0.7412 | 0.7257 | 0.7615 | 0.7452 | 0.5981 | 0.7658 |
| average_mse | 0.7456 | 0.7283 | 0.7649 | 0.7467 | 0.5970 | 0.7697 |
| cross_kl | 0.7513 | 0.7213 | 0.7578 | 0.7388 | 0.5952 | 0.7610 |
| cross_mse | 0.7469 | 0.7254 | 0.7648 | 0.7451 | 0.5920 | 0.7674 |
| ct_kl | 0.7308 | 0.7236 | 0.7568 | 0.7457 | 0.5949 | 0.7642 |
| ct_mse | 0.7355 | 0.7257 | 0.7619 | 0.7502 | 0.5892 | 0.7687 |
| joint_aux | 0.8336 | 0.7521 | 0.7943 | 0.7732 | 0.6141 | 0.7956 |
| joint_new | 0.8272 | 0.7497 | 0.7944 | 0.7678 | 0.6096 | 0.7938 |
| joint_residual | 0.8226 | 0.7515 | 0.7938 | 0.7693 | 0.6240 | 0.7916 |
| joint_warm_c | 0.8338 | 0.7506 | 0.7915 | 0.7731 | 0.6002 | 0.7980 |
| joint_warm_d | 0.8557 | 0.7509 | 0.7932 | 0.7741 | 0.5963 | 0.7996 |
| joint_warm_initial | 0.8261 | 0.7478 | 0.7900 | 0.7735 | 0.5982 | 0.7949 |
| pa_kl | 0.7462 | 0.7190 | 0.7569 | 0.7376 | 0.5966 | 0.7576 |
| pa_mse | 0.7474 | 0.7226 | 0.7635 | 0.7399 | 0.5959 | 0.7626 |
Historical independently trained PA/CT equal-risk baseline: C=0.7569. It is a comparison only and does not initialize these teachers.


## Independent branch preservation

| arm | split | pa_c | ct_c | pa_EE | ct_EE | pa_EC | ct_EC | risk_spearman |
|---|---|---|---|---|---|---|---|---|
| joint_aux | train | 0.8165 | 0.7798 | 0.6353 | 0.6223 | 0.8745 | 0.8302 | 0.6493 |
| joint_aux | val | 0.7387 | 0.7028 | 0.5862 | 0.5862 | 0.7869 | 0.7396 | 0.6050 |
| joint_new | train | 0.7958 | 0.7874 | 0.6249 | 0.6268 | 0.8506 | 0.8387 | 0.6304 |
| joint_new | val | 0.7353 | 0.7027 | 0.5896 | 0.5883 | 0.7813 | 0.7388 | 0.5916 |
| joint_residual | train | 0.7983 | 0.7528 | 0.6209 | 0.6063 | 0.8551 | 0.7997 | 0.5460 |
| joint_residual | val | 0.7377 | 0.6879 | 0.5892 | 0.5916 | 0.7846 | 0.7182 | 0.5479 |
| joint_warm_c | train | 0.8171 | 0.7856 | 0.6370 | 0.6145 | 0.8747 | 0.8403 | 0.6579 |
| joint_warm_c | val | 0.7382 | 0.7072 | 0.5860 | 0.5760 | 0.7863 | 0.7486 | 0.6052 |
| joint_warm_d | train | 0.8509 | 0.7921 | 0.6722 | 0.6198 | 0.9082 | 0.8472 | 0.6805 |
| joint_warm_d | val | 0.7339 | 0.7065 | 0.5787 | 0.5715 | 0.7829 | 0.7491 | 0.5885 |
| joint_warm_initial | train | 0.8234 | 0.7662 | 0.6444 | 0.6011 | 0.8807 | 0.8190 | 0.6768 |
| joint_warm_initial | val | 0.7382 | 0.7045 | 0.5881 | 0.5725 | 0.7855 | 0.7461 | 0.6204 |

Both PA and CT risks are independent input branches; the optional cross residual is separate. Calibration buffers use only full training predictions and refresh before/after each epoch without consuming training RNG. Fixed averaging refers to standardized branch risks. Auxiliary coefficients0.3 are fixed, not validation tuned. Zero residual starts exactly at the contemporaneous random-initialized base risk fusion; it does not start at the trained unimodal baseline performance.

## Cox/KD gradient direction

| arm | stage | cosine | negative_fraction | cox_norm | kd_norm |
|---|---|---|---|---|---|
| average_kl | early | 0.5504 | 0.0109 | 9.4964 | 4.9162 |
| average_kl | late | 0.4277 | 0.0291 | 7.1494 | 3.0161 |
| average_kl | middle | 0.4872 | 0.0136 | 8.0682 | 3.6406 |
| average_mse | early | 0.5222 | 0.0248 | 9.3716 | 10.6027 |
| average_mse | late | 0.4377 | 0.0504 | 7.1769 | 6.2817 |
| average_mse | middle | 0.4822 | 0.0321 | 8.1117 | 7.6317 |
| cross_kl | early | 0.5802 | 0.0067 | 9.8706 | 5.2365 |
| cross_kl | late | 0.4806 | 0.0298 | 7.0898 | 3.0632 |
| cross_kl | middle | 0.5132 | 0.0114 | 7.9687 | 3.8256 |
| cross_mse | early | 0.5658 | 0.0115 | 9.8396 | 11.3677 |
| cross_mse | late | 0.5045 | 0.0363 | 7.4056 | 6.8286 |
| cross_mse | middle | 0.5419 | 0.0206 | 8.2102 | 8.1532 |
| ct_kl | early | 0.4685 | 0.0339 | 9.5557 | 4.7419 |
| ct_kl | late | 0.3251 | 0.0815 | 7.1112 | 2.9948 |
| ct_kl | middle | 0.3724 | 0.0780 | 8.0149 | 3.4608 |
| ct_mse | early | 0.4226 | 0.0555 | 9.1675 | 9.8923 |
| ct_mse | late | 0.2936 | 0.1278 | 6.8655 | 5.8213 |
| ct_mse | middle | 0.3504 | 0.0918 | 7.8315 | 7.0484 |
| pa_kl | early | 0.5542 | 0.0088 | 9.6749 | 5.4670 |
| pa_kl | late | 0.4459 | 0.0186 | 7.0915 | 3.2737 |
| pa_kl | middle | 0.4849 | 0.0149 | 7.8895 | 4.0449 |
| pa_mse | early | 0.5445 | 0.0162 | 9.6519 | 11.5821 |
| pa_mse | late | 0.4779 | 0.0331 | 7.2977 | 6.9433 |
| pa_mse | middle | 0.5085 | 0.0242 | 8.0649 | 8.4773 |

Unweighted gradient cosine and negative fraction are measured per training update at common network parameters. Positive lambda does not change cosine sign. Zero-norm cases are undefined. Stage bins are relative thirds of each run update count, not aligned patient exposures. A negative training gradient cosine alone does not establish damage to validation generalization.

## Teacher sources

CT/PA/independent-risk-average/PAMT-cross source targets are in-sample predictions from their matching outer training fold. Each source is calibrated to training mean0/SD1; average source first combines separately standardized PA/CT risks, then standardizes the combined training target. Thus earlier raw-target students are not exact matched controls. Teacher selection used historical outer validation, so this remains exploratory and does not resolve all target leakage/selection questions. Distillation gradients transmit output knowledge only; no hidden-feature alignment is introduced. Student weights initialize anew, even for CT self-distillation.

All v8 hyperparameters remain fixed: seed123, Adam1e-4/WD5e-4/dropout.25,32 merged-tail groups,30epochs/patience10. Joint teacher uses vectorized patient groups32; historical PA baseline trained one patient at a time before group loss, so exact stochastic trajectories differ.
