# Projection learning-rate intervention after epoch5

All studies completed on the same v8 five folds, seed123. Fixed epoch30 primary endpoint; no validation-selected learning rate or checkpoint. Pathology adds15 continuations; its baseline and freeze controls are unchanged test41 predictions. Teacher has25 continuations after five newly initialized joint warmups.

## pathology

| arm      |   epoch | split   |   projection_drift |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:---------|--------:|:--------|-------------------:|---------:|-------:|-------:|----------:|----------:|
| baseline |       5 | train   |           nan      |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| baseline |       5 | val     |           nan      |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| baseline |      30 | train   |           nan      |   0.9696 | 0.8833 | 0.9972 |    0.9934 |    0.9933 |
| baseline |      30 | val     |           nan      |   0.6919 | 0.5559 | 0.7349 |    0.7195 |    0.7081 |
| freeze   |       5 | train   |             0.0000 |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| freeze   |       5 | val     |             0.0000 |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| freeze   |      30 | train   |             0.0000 |   0.8495 | 0.6529 | 0.9124 |    0.8989 |    0.8909 |
| freeze   |      30 | val     |             0.0000 |   0.7377 | 0.5778 | 0.7883 |    0.7787 |    0.7597 |
| lr1e-5   |       5 | train   |             0.0000 |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| lr1e-5   |       5 | val     |             0.0000 |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| lr1e-5   |      30 | train   |             0.0409 |   0.8986 | 0.7072 | 0.9598 |    0.9452 |    0.9463 |
| lr1e-5   |      30 | val     |             0.0409 |   0.7242 | 0.5663 | 0.7741 |    0.7620 |    0.7494 |
| lr1e-6   |       5 | train   |             0.0000 |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| lr1e-6   |       5 | val     |             0.0000 |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| lr1e-6   |      30 | train   |             0.0046 |   0.8552 | 0.6564 | 0.9188 |    0.9046 |    0.8981 |
| lr1e-6   |      30 | val     |             0.0046 |   0.7362 | 0.5750 | 0.7870 |    0.7767 |    0.7585 |
| lr5e-5   |       5 | train   |             0.0000 |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| lr5e-5   |       5 | val     |             0.0000 |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| lr5e-5   |      30 | train   |             0.1468 |   0.9608 | 0.8548 | 0.9947 |    0.9902 |    0.9890 |
| lr5e-5   |      30 | val     |             0.1468 |   0.6945 | 0.5489 | 0.7405 |    0.7239 |    0.7156 |

## teacher

| arm      |   epoch | split   |   projection_drift |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:---------|--------:|:--------|-------------------:|---------:|-------:|-------:|----------:|----------:|
| baseline |       5 | train   |             0.0000 |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| baseline |       5 | val     |             0.0000 |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| baseline |      30 | train   |             0.1047 |   0.9487 | 0.8122 | 0.9925 |    0.9819 |    0.9871 |
| baseline |      30 | val     |             0.1047 |   0.7061 | 0.5622 | 0.7516 |    0.7441 |    0.7239 |
| freeze   |       5 | train   |             0.0000 |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze   |       5 | val     |             0.0000 |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze   |      30 | train   |             0.0000 |   0.9373 | 0.7810 | 0.9873 |    0.9714 |    0.9798 |
| freeze   |      30 | val     |             0.0000 |   0.7268 | 0.5896 | 0.7702 |    0.7614 |    0.7479 |
| lr1e-5   |       5 | train   |             0.0000 |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| lr1e-5   |       5 | val     |             0.0000 |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| lr1e-5   |      30 | train   |             0.0168 |   0.9468 | 0.8052 | 0.9921 |    0.9787 |    0.9861 |
| lr1e-5   |      30 | val     |             0.0168 |   0.7217 | 0.5829 | 0.7656 |    0.7584 |    0.7397 |
| lr1e-6   |       5 | train   |             0.0000 |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| lr1e-6   |       5 | val     |             0.0000 |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| lr1e-6   |      30 | train   |             0.0019 |   0.9392 | 0.7863 | 0.9881 |    0.9722 |    0.9806 |
| lr1e-6   |      30 | val     |             0.0019 |   0.7320 | 0.5936 | 0.7757 |    0.7690 |    0.7508 |
| lr5e-5   |       5 | train   |             0.0000 |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| lr5e-5   |       5 | val     |             0.0000 |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| lr5e-5   |      30 | train   |             0.0628 |   0.9518 | 0.8222 | 0.9933 |    0.9840 |    0.9883 |
| lr5e-5   |      30 | val     |             0.0628 |   0.7142 | 0.5713 | 0.7593 |    0.7483 |    0.7295 |

## Conditional paired endpoint comparisons

| study     | arm    | reference   |   delta |   lower |   upper |   positive_folds |
|:----------|:-------|:------------|--------:|--------:|--------:|-----------------:|
| pathology | lr5e-5 | baseline    |  0.0026 | -0.0045 |  0.0095 |                4 |
| pathology | lr5e-5 | freeze      | -0.0433 | -0.0614 | -0.0256 |                0 |
| pathology | lr1e-5 | baseline    |  0.0323 |  0.0182 |  0.0470 |                5 |
| pathology | lr1e-5 | freeze      | -0.0135 | -0.0230 | -0.0039 |                0 |
| pathology | lr1e-6 | baseline    |  0.0443 |  0.0254 |  0.0639 |                5 |
| pathology | lr1e-6 | freeze      | -0.0016 | -0.0037 |  0.0006 |                0 |
| pathology | freeze | baseline    |  0.0459 |  0.0263 |  0.0660 |                5 |
| teacher   | lr5e-5 | baseline    |  0.0081 | -0.0015 |  0.0175 |                3 |
| teacher   | lr5e-5 | freeze      | -0.0126 | -0.0253 |  0.0011 |                1 |
| teacher   | lr1e-5 | baseline    |  0.0156 |  0.0016 |  0.0290 |                4 |
| teacher   | lr1e-5 | freeze      | -0.0051 | -0.0119 |  0.0021 |                2 |
| teacher   | lr1e-6 | baseline    |  0.0258 |  0.0094 |  0.0417 |                4 |
| teacher   | lr1e-6 | freeze      |  0.0051 | -0.0006 |  0.0102 |                5 |
| teacher   | freeze | baseline    |  0.0207 |  0.0044 |  0.0360 |                4 |

The named rate applies only to the first1280→512 projection after epoch5. Other parameters keep1e-4, Adam moments are retained, coupled WD5e-4 and dropout.25 stay fixed. Teacher uses Cox+10PAMT Top2 throughout; its CT branch, pathology branch, Q projection and fusion train jointly from the teacher’s own new initialization. Rate0 freezes only the compression parameters; training-mode dropout stays active. Unchanged weights do not imply unchanged downstream attention outputs.

## How to assess the result

Improving epoch30 over a deteriorated baseline shows reduced late degradation; it does not establish improvement over early stopping or over the original best teacher. Compare each method with both its epoch5 performance and freeze control, including EE/EC, AUC and fold consistency. Projection drift describes parameter displacement, not biological feature preservation. Any pathology effect need not transfer to a jointly trained teacher. No new learning rate is selected or copied into the main method by this diagnostic.

## Limits

Single seed, extensively reused cohort, multiple uncorrected comparisons. Bootstrap resamples patients within each fold conditional on fixed models and excludes training/selection uncertainty. These interventions change joint optimization and cannot assign a unique causal contribution to projection parameter count. Pathology diagnostic checkpoint reuse does not initialize any proposed teacher/student. No teacher/student loads trained unimodal weights.
