# v8 Gated Cross-Attention teacher comparison

Verified all five workflows: five folds, 721 unique validation patients, saved checkpoints, matched Train/Val labels via cohort CT-to-pathology ID mapping, and recomputed Train/Val C-index.

Ordinary five-fold CV with outer-validation best-epoch selection; seed123. Radiomics globally prefiltered without outcomes; exploratory results.

| Model | Train C | Val C | AUC36 | AUC60 | Gap |
|---|---:|---:|---:|---:|---:|
| PA ABMIL | 0.8232 | 0.7431 | 0.7858 | 0.7596 | 0.0800 |
| PA Gated | 0.8342 | 0.7474 | 0.7910 | 0.7660 | 0.0868 |
| CT Radiomics | 0.7645 | 0.7184 | 0.7527 | 0.7372 | 0.0461 |
| Teacher ABMIL | 0.8707 | 0.7547 | 0.7939 | 0.7758 | 0.1160 |
| Teacher Gated | 0.8402 | 0.7506 | 0.7908 | 0.7678 | 0.0896 |

| Fold | PA Gated | Teacher ABMIL | Teacher Gated | New − PA | New − old |
|---|---:|---:|---:|---:|---:|
| 0 | 0.7353 | 0.7503 | 0.7475 | +0.0122 | -0.0028 |
| 1 | 0.7764 | 0.7752 | 0.7830 | +0.0067 | +0.0078 |
| 2 | 0.7225 | 0.7452 | 0.7364 | +0.0139 | -0.0089 |
| 3 | 0.7881 | 0.7744 | 0.7730 | -0.0151 | -0.0014 |
| 4 | 0.7148 | 0.7283 | 0.7129 | -0.0019 | -0.0154 |

New minus PA: mean +0.003149, positive folds 3/5.

New minus old: mean -0.004112, positive folds 1/5.

Gated teacher does not consistently improve the matched Gated pathology baseline; its mean Val C-index is below the existing ABMIL teacher. Single-seed results do not establish statistical superiority.
