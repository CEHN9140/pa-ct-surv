# v8 Gated ABMIL matched comparison

All 10 runs completed five folds. Train/Val C-index was recomputed from saved predictions; matched patient labels and 721 unique validation patients were verified for each run.

Ordinary five-fold CV with outer validation choosing the best epoch; single seed 123. Results are exploratory, not nested CV or independent testing.

| Configuration | Model | Train C | Val C | AUC36 | AUC60 | Gap |
|---|---|---:|---:|---:|---:|---:|
| eagle_top25_virchow2_cls_raw | ABMIL | 0.8232 | 0.7431 | 0.7858 | 0.7596 | 0.0800 |
| eagle_top25_virchow2_cls_raw | Gated | 0.8342 | 0.7474 | 0.7910 | 0.7660 | 0.0868 |
| trident_uni_l2_full | ABMIL | 0.7912 | 0.7403 | 0.7809 | 0.7564 | 0.0509 |
| trident_uni_l2_full | Gated | 0.7857 | 0.7371 | 0.7792 | 0.7516 | 0.0486 |
| trident_uni_raw_cluster128 | ABMIL | 0.8409 | 0.7455 | 0.7893 | 0.7641 | 0.0954 |
| trident_uni_raw_cluster128 | Gated | 0.8373 | 0.7440 | 0.7892 | 0.7664 | 0.0933 |
| trident_uni_raw_full | ABMIL | 0.8212 | 0.7452 | 0.7856 | 0.7627 | 0.0760 |
| trident_uni_raw_full | Gated | 0.8200 | 0.7431 | 0.7871 | 0.7623 | 0.0768 |
| trident_uni_raw_random128 | ABMIL | 0.8359 | 0.7457 | 0.7889 | 0.7662 | 0.0902 |
| trident_uni_raw_random128 | Gated | 0.8327 | 0.7448 | 0.7883 | 0.7655 | 0.0879 |

## Gated minus ordinary ABMIL

| Configuration | Mean delta C | Positive folds | Fold deltas 0–4 |
|---|---:|---:|---|
| eagle_top25_virchow2_cls_raw | +0.0043 | 3/5 | -0.0006, +0.0086, -0.0028, +0.0108, +0.0053 |
| trident_uni_l2_full | -0.0032 | 0/5 | -0.0030, -0.0015, -0.0006, -0.0077, -0.0032 |
| trident_uni_raw_cluster128 | -0.0016 | 1/5 | -0.0039, -0.0072, +0.0078, -0.0035, -0.0010 |
| trident_uni_raw_full | -0.0021 | 2/5 | -0.0024, -0.0070, +0.0020, -0.0033, +0.0004 |
| trident_uni_raw_random128 | -0.0009 | 2/5 | -0.0002, -0.0101, +0.0056, -0.0008, +0.0010 |
