# v8 MedicalNet spatial-token teachers

Both new teachers completed five folds. Saved Train/Val predictions were used to recompute C-index; checkpoints, cohort labels, fold membership and 721 unique validation patients verified.

Ordinary five-fold CV, outer-validation best-epoch selection, seed123. CPU pathology/Radiomics and GPU MedicalNet workflows share core hyperparameters but differ in encoder/input/compute. Exploratory comparisons.

| Model | Train C | Val C | AUC36 | AUC60 |
|---|---:|---:|---:|---:|
| PA ABMIL | 0.8232 | 0.7431 | 0.7858 | 0.7596 |
| PA Gated | 0.8342 | 0.7474 | 0.7910 | 0.7660 |
| CT MedicalNet | 0.7238 | 0.7088 | 0.7378 | 0.7192 |
| CT Radiomics | 0.7645 | 0.7184 | 0.7527 | 0.7372 |
| MedicalNet Teacher ABMIL | 0.8516 | 0.7496 | 0.7864 | 0.7700 |
| MedicalNet Teacher Gated | 0.8399 | 0.7497 | 0.7911 | 0.7718 |
| Radiomics Teacher Gated | 0.8402 | 0.7506 | 0.7908 | 0.7678 |
| Radiomics Teacher ABMIL | 0.8707 | 0.7547 | 0.7939 | 0.7758 |

| Fold | PA ABMIL | DL Teacher ABMIL | PA Gated | DL Teacher Gated |
|---|---:|---:|---:|---:|
| 0 | 0.7359 | 0.7328 | 0.7353 | 0.7395 |
| 1 | 0.7678 | 0.7693 | 0.7764 | 0.7651 |
| 2 | 0.7253 | 0.7390 | 0.7225 | 0.7372 |
| 3 | 0.7773 | 0.7873 | 0.7881 | 0.7744 |
| 4 | 0.7095 | 0.7195 | 0.7148 | 0.7325 |

ABMIL DLTeacher minus PA: +0.006442, 4/5 positive folds.

ABMIL DLTeacher minus RadioTeacher: -0.005085, 1/5 positive folds.

Gated DLTeacher minus PA: +0.002303, 3/5 positive folds.

Gated DLTeacher minus RadioTeacher: -0.000845, 3/5 positive folds.
