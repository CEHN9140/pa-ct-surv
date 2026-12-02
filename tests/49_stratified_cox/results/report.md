# Collection-stratified Cox intervention

Both arms use identical128-person batches and within-batch STOP selection. Collection labels are not verified technical domains. Stratified loss does not identify arbitrary cross-stratum offsets; global raw-risk metrics are secondary. Single-seed exploratory five-fold comparison.

|                           |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:--------------------------|---------:|-------:|-------:|----------:|----------:|
| ('ct', 'ordinary')        |   0.6988 | 0.5652 | 0.7409 |    0.7322 |    0.7212 |
| ('ct', 'stratified')      |   0.6996 | 0.5698 | 0.7405 |    0.7334 |    0.7195 |
| ('pa', 'ordinary')        |   0.7301 | 0.5788 | 0.7778 |    0.7736 |    0.7500 |
| ('pa', 'stratified')      |   0.7305 | 0.5826 | 0.7772 |    0.7741 |    0.7516 |
| ('teacher', 'ordinary')   |   0.7455 | 0.6054 | 0.7896 |    0.7910 |    0.7642 |
| ('teacher', 'stratified') |   0.7446 | 0.6133 | 0.7860 |    0.7893 |    0.7662 |

|                           |   within_cindex |   within_EE |   within_EC |   cross_cindex |   cross_EE |   cross_EC |
|:--------------------------|----------------:|------------:|------------:|---------------:|-----------:|-----------:|
| ('ct', 'ordinary')        |          0.6847 |      0.5626 |      0.7293 |         0.7164 |     0.5691 |     0.7548 |
| ('ct', 'stratified')      |          0.6864 |      0.5675 |      0.7298 |         0.7159 |     0.5729 |     0.7531 |
| ('pa', 'ordinary')        |          0.7146 |      0.5696 |      0.7681 |         0.7491 |     0.5934 |     0.7893 |
| ('pa', 'stratified')      |          0.7165 |      0.5770 |      0.7680 |         0.7478 |     0.5913 |     0.7882 |
| ('teacher', 'ordinary')   |          0.7328 |      0.6076 |      0.7788 |         0.7610 |     0.6014 |     0.8022 |
| ('teacher', 'stratified') |          0.7296 |      0.6093 |      0.7738 |         0.7630 |     0.6193 |     0.8001 |
