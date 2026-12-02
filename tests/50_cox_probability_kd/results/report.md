# Cox survival-probability KL distillation

Same internally-selected joint PAMT10 teacher for all students. New student initialization, same FIT/STOP and full refit protocol. Each model has its own train-only Breslow baseline; the student baseline is refreshed each epoch and detached. Probability bins at24/60 re-express one scalar risk and do not add teacher information. Teacher training targets are in-sample, not OOF; innerSTOP also selected the existing teacher; Outer Val never selects models. Repeated-cohort and one-seed limits remain. Historical outer-selected teacher .757 is not the matched reference here.

| variant           |   cindex |     EE |     EC |   auc_36m |   auc_60m |   Brier_36m |   Brier_60m |   IBS_6_60 |   Antolini_60m |
|:------------------|---------:|-------:|-------:|----------:|----------:|------------:|------------:|-----------:|---------------:|
| cox_only          |   0.7013 | 0.5677 | 0.7434 |    0.7373 |    0.7206 |      0.1609 |      0.1965 |     0.1444 |         0.7099 |
| listwise10_T8     |   0.7098 | 0.5853 | 0.7490 |    0.7508 |    0.7291 |      0.1589 |      0.1963 |     0.1431 |         0.7197 |
| mse10             |   0.7073 | 0.5681 | 0.7511 |    0.7443 |    0.7262 |      0.1578 |      0.1951 |     0.1420 |         0.7158 |
| probability_kl1   |   0.7015 | 0.5741 | 0.7416 |    0.7360 |    0.7188 |      0.1594 |      0.1946 |     0.1430 |         0.7098 |
| probability_kl10  |   0.6958 | 0.5637 | 0.7374 |    0.7319 |    0.7162 |      0.1595 |      0.1941 |     0.1433 |         0.7038 |
| teacher_reference |   0.7340 | 0.5977 | 0.7770 |    0.7773 |    0.7498 |      0.1546 |      0.1953 |     0.1398 |         0.7421 |
