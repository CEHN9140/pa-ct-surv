# Missing recovery controls and module-freezing interventions

Both studies completed and independently re-evaluated. Five saved v8 folds, 721 patients / 251 events. Main-flow files and splits are unchanged.

## CT recovery and ensemble controls

| model                   | split   |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:------------------------|:--------|---------:|-------:|-------:|----------:|----------:|
| ct_baseline             | train   |   0.7645 | 0.6027 | 0.8163 |    0.8037 |    0.7970 |
| ct_baseline             | val     |   0.7184 | 0.5850 | 0.7604 |    0.7527 |    0.7372 |
| dfs_ridge_cox           | train   |   0.7558 | 0.6172 | 0.8002 |    0.7986 |    0.7743 |
| dfs_ridge_cox           | val     |   0.7224 | 0.6092 | 0.7580 |    0.7691 |    0.7344 |
| dfs_ridge_cox_plus_ct   | train   |   0.7682 | 0.6166 | 0.8168 |    0.8112 |    0.7946 |
| dfs_ridge_cox_plus_ct   | val     |   0.7300 | 0.6027 | 0.7700 |    0.7723 |    0.7462 |
| fusion_recovery         | train   |   0.7576 | 0.6231 | 0.8006 |    0.8043 |    0.7780 |
| fusion_recovery         | val     |   0.7288 | 0.6044 | 0.7679 |    0.7722 |    0.7465 |
| fusion_recovery_plus_ct | train   |   0.7704 | 0.6204 | 0.8183 |    0.8153 |    0.7980 |
| fusion_recovery_plus_ct | val     |   0.7331 | 0.6020 | 0.7744 |    0.7741 |    0.7524 |
| pa_recovery             | train   |   0.7472 | 0.6195 | 0.7881 |    0.7936 |    0.7660 |
| pa_recovery             | val     |   0.7280 | 0.6107 | 0.7650 |    0.7740 |    0.7452 |
| pa_recovery_plus_ct     | train   |   0.7669 | 0.6195 | 0.8141 |    0.8117 |    0.7937 |
| pa_recovery_plus_ct     | val     |   0.7339 | 0.6040 | 0.7748 |    0.7769 |    0.7546 |
| self_ridge              | train   |   0.7510 | 0.6055 | 0.7976 |    0.7891 |    0.7792 |
| self_ridge              | val     |   0.7270 | 0.5947 | 0.7686 |    0.7617 |    0.7500 |
| self_ridge_plus_ct      | train   |   0.7602 | 0.6057 | 0.8096 |    0.7993 |    0.7915 |
| self_ridge_plus_ct      | val     |   0.7288 | 0.5956 | 0.7708 |    0.7645 |    0.7505 |

Matched paired validation comparisons (nominal conditional 95% intervals):

| model                   | reference             |   delta |   lower |   upper |   positive_folds |
|:------------------------|:----------------------|--------:|--------:|--------:|-----------------:|
| self_ridge              | ct_baseline           |  0.0086 | -0.0059 |  0.0229 |                4 |
| dfs_ridge_cox           | ct_baseline           |  0.0040 | -0.0167 |  0.0234 |                3 |
| pa_recovery             | ct_baseline           |  0.0096 | -0.0125 |  0.0299 |                3 |
| fusion_recovery         | ct_baseline           |  0.0104 | -0.0103 |  0.0285 |                3 |
| self_ridge_plus_ct      | ct_baseline           |  0.0104 |  0.0023 |  0.0183 |                4 |
| dfs_ridge_cox_plus_ct   | ct_baseline           |  0.0115 | -0.0003 |  0.0229 |                5 |
| pa_recovery_plus_ct     | ct_baseline           |  0.0155 |  0.0029 |  0.0279 |                5 |
| fusion_recovery_plus_ct | ct_baseline           |  0.0147 |  0.0027 |  0.0263 |                5 |
| pa_recovery             | self_ridge            |  0.0010 | -0.0177 |  0.0201 |                3 |
| pa_recovery_plus_ct     | self_ridge_plus_ct    |  0.0051 | -0.0056 |  0.0157 |                3 |
| pa_recovery             | dfs_ridge_cox         |  0.0056 | -0.0057 |  0.0165 |                3 |
| pa_recovery_plus_ct     | dfs_ridge_cox_plus_ct |  0.0040 | -0.0019 |  0.0101 |                4 |
| fusion_recovery         | self_ridge            |  0.0018 | -0.0154 |  0.0186 |                3 |
| fusion_recovery_plus_ct | self_ridge_plus_ct    |  0.0043 | -0.0051 |  0.0133 |                3 |
| fusion_recovery         | dfs_ridge_cox         |  0.0064 | -0.0036 |  0.0157 |                3 |
| fusion_recovery_plus_ct | dfs_ridge_cox_plus_ct |  0.0032 | -0.0021 |  0.0087 |                3 |

Self-Ridge fits the CT baseline training risk; DFS Ridge-Cox fits observed time/event. Both use the test40 alpha grid and training-only inner selection. PA/fusion recoveries are unchanged test40 outputs. All averages standardize each risk using full outer-training predictions and use fixed weights0.5/0.5. An advantage over CT alone is insufficient to identify pathology knowledge transfer: compare specifically with self-Ridge+CT and Ridge-Cox+CT. Exceeding these controls would support a teacher-source contribution for these fitted readers, not prove its biological origin or a guaranteed dual-branch student benefit. A negative comparison would favor the simpler ensemble explanation and discourage immediate dual-branch expansion.

## Epoch5 single-module freezes

| arm              |   epoch | split   |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:-----------------|--------:|:--------|---------:|-------:|-------:|----------:|----------:|
| baseline         |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| baseline         |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| baseline         |      10 | train   |   0.8574 | 0.6607 | 0.9204 |    0.9085 |    0.9010 |
| baseline         |      10 | val     |   0.7296 | 0.5664 | 0.7811 |    0.7695 |    0.7491 |
| baseline         |      20 | train   |   0.9379 | 0.7835 | 0.9872 |    0.9772 |    0.9782 |
| baseline         |      20 | val     |   0.6946 | 0.5546 | 0.7388 |    0.7297 |    0.7155 |
| baseline         |      30 | train   |   0.9696 | 0.8833 | 0.9972 |    0.9934 |    0.9933 |
| baseline         |      30 | val     |   0.6919 | 0.5559 | 0.7349 |    0.7195 |    0.7081 |
| freeze_attention |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| freeze_attention |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| freeze_attention |      10 | train   |   0.8516 | 0.6568 | 0.9139 |    0.9030 |    0.8939 |
| freeze_attention |      10 | val     |   0.7344 | 0.5707 | 0.7860 |    0.7737 |    0.7542 |
| freeze_attention |      20 | train   |   0.9236 | 0.7524 | 0.9784 |    0.9661 |    0.9678 |
| freeze_attention |      20 | val     |   0.7045 | 0.5418 | 0.7559 |    0.7409 |    0.7267 |
| freeze_attention |      30 | train   |   0.9568 | 0.8443 | 0.9929 |    0.9876 |    0.9860 |
| freeze_attention |      30 | val     |   0.6923 | 0.5549 | 0.7358 |    0.7200 |    0.7099 |
| freeze_patch     |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| freeze_patch     |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| freeze_patch     |      10 | train   |   0.8175 | 0.6373 | 0.8751 |    0.8676 |    0.8507 |
| freeze_patch     |      10 | val     |   0.7412 | 0.5822 | 0.7913 |    0.7839 |    0.7614 |
| freeze_patch     |      20 | train   |   0.8350 | 0.6435 | 0.8962 |    0.8850 |    0.8731 |
| freeze_patch     |      20 | val     |   0.7404 | 0.5812 | 0.7907 |    0.7835 |    0.7599 |
| freeze_patch     |      30 | train   |   0.8495 | 0.6529 | 0.9124 |    0.8989 |    0.8909 |
| freeze_patch     |      30 | val     |   0.7377 | 0.5778 | 0.7883 |    0.7787 |    0.7597 |
| freeze_post      |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| freeze_post      |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| freeze_post      |      10 | train   |   0.8456 | 0.6534 | 0.9071 |    0.8959 |    0.8857 |
| freeze_post      |      10 | val     |   0.7327 | 0.5721 | 0.7834 |    0.7743 |    0.7516 |
| freeze_post      |      20 | train   |   0.9094 | 0.7276 | 0.9676 |    0.9544 |    0.9562 |
| freeze_post      |      20 | val     |   0.7062 | 0.5635 | 0.7513 |    0.7409 |    0.7225 |
| freeze_post      |      30 | train   |   0.9491 | 0.8181 | 0.9911 |    0.9840 |    0.9843 |
| freeze_post      |      30 | val     |   0.7002 | 0.5535 | 0.7465 |    0.7281 |    0.7180 |

| arm              | reference   |   delta |   lower |   upper |   positive_folds |
|:-----------------|:------------|--------:|--------:|--------:|-----------------:|
| freeze_patch     | baseline    |  0.0459 |  0.0263 |  0.0660 |                5 |
| freeze_attention | baseline    |  0.0005 | -0.0125 |  0.0129 |                2 |
| freeze_post      | baseline    |  0.0083 | -0.0051 |  0.0207 |                3 |

All branches share their fold-specific epoch5 model, Adam moments and RNG states. No optimizer reset at the fork. Baseline epoch5/30 risks reproduce test40. Frozen parameter tensors were checked exactly against the shared checkpoint. Train/Val metrics use the same fixed checkpoint in eval mode. Patient-order hashes match across arms. Only the named parameter tensors are frozen: dropout stays active, and changing compression can change attention outputs even when attention parameters are frozen. Post means only512→256; risk head256→1 stays trainable. A benefit identifies an intervention effect on joint optimization, not the unique module causing overfitting.

## Limits

Outer-validation-selected existing teacher/CT risks and in-sample teacher targets are inherited. Three-fold probe CV does not retrain source models. Fixed epoch endpoints avoid selecting a freeze checkpoint using outer validation, but this same cohort has been explored repeatedly. One seed, multiple descriptive contrasts, no multiplicity adjustment. Bootstrap resamples patients within folds conditional on fixed models; it excludes training/selection uncertainty. These unimodal freezes and independent CT ensembles are diagnostic comparisons, not a replacement proposed teacher/student method. No teacher/student is initialized from trained unimodal baselines. No new dual-branch architecture is selected or trained in this experiment.
