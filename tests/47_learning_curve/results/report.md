# Training-size learning curves

Fixed v8 validation patients, nested jointly stratified subsets; one sampling seed. Neural STOP selection and new subset refits; Ridge train-only3fold alpha selection. Error bars are fold SD, not independent-patient confidence intervals. Updates per epoch differ with training size and are saved.

|                  |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:-----------------|---------:|-------:|-------:|----------:|----------:|
| ('ct', 25)       |   0.6966 | 0.5710 | 0.7362 |    0.7300 |    0.7106 |
| ('ct', 50)       |   0.6969 | 0.5731 | 0.7359 |    0.7338 |    0.7189 |
| ('ct', 75)       |   0.7111 | 0.5839 | 0.7512 |    0.7444 |    0.7320 |
| ('ct', 100)      |   0.7013 | 0.5677 | 0.7434 |    0.7373 |    0.7206 |
| ('pa', 25)       |   0.7110 | 0.5863 | 0.7502 |    0.7457 |    0.7294 |
| ('pa', 50)       |   0.7280 | 0.6008 | 0.7681 |    0.7701 |    0.7381 |
| ('pa', 75)       |   0.7370 | 0.5941 | 0.7821 |    0.7775 |    0.7479 |
| ('pa', 100)      |   0.7321 | 0.5836 | 0.7790 |    0.7733 |    0.7478 |
| ('ridge', 25)    |   0.7097 | 0.5898 | 0.7474 |    0.7473 |    0.7282 |
| ('ridge', 50)    |   0.7250 | 0.6002 | 0.7644 |    0.7631 |    0.7395 |
| ('ridge', 75)    |   0.7246 | 0.5862 | 0.7682 |    0.7672 |    0.7365 |
| ('ridge', 100)   |   0.7323 | 0.5762 | 0.7815 |    0.7724 |    0.7531 |
| ('teacher', 25)  |   0.7239 | 0.6035 | 0.7619 |    0.7714 |    0.7403 |
| ('teacher', 50)  |   0.7346 | 0.6122 | 0.7731 |    0.7819 |    0.7517 |
| ('teacher', 75)  |   0.7335 | 0.6018 | 0.7750 |    0.7849 |    0.7517 |
| ('teacher', 100) |   0.7340 | 0.5977 | 0.7770 |    0.7773 |    0.7498 |
