# Survival-objective controls

Identical PA/CT bodies, new initialization, fixed24/60month cuts; innerSTOP selection then full training refit. All ranking scores are negative RMST0-60; probability metrics use train-only calibration/censoring. C0/C1 differ in optimizer updates as well as risk sets; no pure batch causal claim. C2/C3 share the exact PCH likelihood and initial functions; they differ in time-specific risk freedom. Cox and PCH raw loss values have different meanings/scales.

|              |   cindex |     EE |     EC |   auc_36m |   auc_60m |   Brier_36m |   Brier_60m |   IBS_6_60 |   Antolini_60m |   objective_loss |
|:-------------|---------:|-------:|-------:|----------:|----------:|------------:|------------:|-----------:|---------------:|-----------------:|
| ('ct', 'C0') |   0.7013 | 0.5677 | 0.7434 |    0.7373 |    0.7206 |      0.1609 |      0.1965 |     0.1444 |         0.7099 |           4.3997 |
| ('ct', 'C1') |   0.6971 | 0.5618 | 0.7397 |    0.7320 |    0.7167 |      0.1608 |      0.1960 |     0.1445 |         0.7056 |           4.3873 |
| ('ct', 'C2') |   0.6974 | 0.5519 | 0.7432 |    0.7310 |    0.7167 |      0.1613 |      0.1960 |     0.1452 |         0.7049 |           2.0550 |
| ('ct', 'C3') |   0.6984 | 0.5511 | 0.7447 |    0.7330 |    0.7180 |      0.1610 |      0.1958 |     0.1450 |         0.7062 |           2.0542 |
| ('pa', 'C0') |   0.7321 | 0.5836 | 0.7790 |    0.7733 |    0.7478 |      0.1535 |      0.1870 |     0.1378 |         0.7385 |           4.3514 |
| ('pa', 'C1') |   0.7304 | 0.5801 | 0.7778 |    0.7729 |    0.7503 |      0.1570 |      0.1890 |     0.1401 |         0.7380 |           4.3679 |
| ('pa', 'C2') |   0.7247 | 0.5729 | 0.7726 |    0.7643 |    0.7440 |      0.1582 |      0.1896 |     0.1419 |         0.7323 |           2.0681 |
| ('pa', 'C3') |   0.7241 | 0.5732 | 0.7717 |    0.7644 |    0.7423 |      0.1576 |      0.1908 |     0.1417 |         0.7319 |           2.0494 |
