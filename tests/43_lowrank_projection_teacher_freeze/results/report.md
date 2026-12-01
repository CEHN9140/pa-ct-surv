# Low-rank projection and joint-teacher module interventions

Both prespecified studies completed. Same v8 five folds, 721 patients / 251 events. Fixed epoch30 endpoint and seed123; no validation rank/module/checkpoint selection. Five new pathology continuations and25 teacher continuations, with unchanged historical baseline/projection-freeze controls.

## pathology

| arm          |   epoch | split   |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:-------------|--------:|:--------|---------:|-------:|-------:|----------:|----------:|
| baseline     |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| baseline     |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| baseline     |      30 | train   |   0.9696 | 0.8833 | 0.9972 |    0.9934 |    0.9933 |
| baseline     |      30 | val     |   0.6919 | 0.5559 | 0.7349 |    0.7195 |    0.7081 |
| freeze_patch |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| freeze_patch |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| freeze_patch |      30 | train   |   0.8495 | 0.6529 | 0.9124 |    0.8989 |    0.8909 |
| freeze_patch |      30 | val     |   0.7377 | 0.5778 | 0.7883 |    0.7787 |    0.7597 |
| lowrank16    |       5 | train   |   0.8061 | 0.6343 | 0.8610 |    0.8550 |    0.8365 |
| lowrank16    |       5 | val     |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| lowrank16    |      30 | train   |   0.8892 | 0.6911 | 0.9526 |    0.9377 |    0.9385 |
| lowrank16    |      30 | val     |   0.7155 | 0.5589 | 0.7650 |    0.7526 |    0.7382 |

## teacher

| arm           |   epoch | split   |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:--------------|--------:|:--------|---------:|-------:|-------:|----------:|----------:|
| baseline      |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| baseline      |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| baseline      |      30 | train   |   0.9487 | 0.8122 | 0.9925 |    0.9819 |    0.9871 |
| baseline      |      30 | val     |   0.7061 | 0.5622 | 0.7516 |    0.7441 |    0.7239 |
| freeze_cross  |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze_cross  |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze_cross  |      30 | train   |   0.9483 | 0.8096 | 0.9927 |    0.9825 |    0.9874 |
| freeze_cross  |      30 | val     |   0.7008 | 0.5527 | 0.7476 |    0.7312 |    0.7194 |
| freeze_ct     |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze_ct     |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze_ct     |      30 | train   |   0.9427 | 0.7981 | 0.9890 |    0.9800 |    0.9824 |
| freeze_ct     |      30 | val     |   0.7054 | 0.5665 | 0.7492 |    0.7392 |    0.7207 |
| freeze_fusion |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze_fusion |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze_fusion |      30 | train   |   0.9257 | 0.7550 | 0.9804 |    0.9623 |    0.9718 |
| freeze_fusion |      30 | val     |   0.7272 | 0.5910 | 0.7702 |    0.7673 |    0.7481 |
| freeze_inputs |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze_inputs |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze_inputs |      30 | train   |   0.9307 | 0.7690 | 0.9824 |    0.9672 |    0.9743 |
| freeze_inputs |      30 | val     |   0.7315 | 0.5925 | 0.7754 |    0.7706 |    0.7522 |
| freeze_patch  |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze_patch  |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze_patch  |      30 | train   |   0.9373 | 0.7810 | 0.9873 |    0.9714 |    0.9798 |
| freeze_patch  |      30 | val     |   0.7268 | 0.5896 | 0.7702 |    0.7614 |    0.7479 |
| freeze_query  |       5 | train   |   0.7869 | 0.6334 | 0.8360 |    0.8316 |    0.8141 |
| freeze_query  |       5 | val     |   0.7430 | 0.6015 | 0.7876 |    0.7879 |    0.7642 |
| freeze_query  |      30 | train   |   0.9469 | 0.8069 | 0.9917 |    0.9803 |    0.9859 |
| freeze_query  |      30 | val     |   0.7150 | 0.5690 | 0.7611 |    0.7503 |    0.7308 |

## Paired fixed-endpoint differences

| study     | arm           | reference    |   delta |   lower |   upper |   positive_folds |
|:----------|:--------------|:-------------|--------:|--------:|--------:|-----------------:|
| pathology | lowrank16     | baseline     |  0.0237 |  0.0097 |  0.0385 |                5 |
| pathology | lowrank16     | freeze_patch | -0.0222 | -0.0358 | -0.0102 |                0 |
| teacher   | freeze_ct     | baseline     | -0.0008 | -0.0120 |  0.0106 |                2 |
| teacher   | freeze_ct     | freeze_patch | -0.0215 | -0.0390 | -0.0034 |                1 |
| teacher   | freeze_query  | baseline     |  0.0089 | -0.0009 |  0.0189 |                4 |
| teacher   | freeze_query  | freeze_patch | -0.0119 | -0.0265 |  0.0034 |                1 |
| teacher   | freeze_cross  | baseline     | -0.0053 | -0.0189 |  0.0080 |                3 |
| teacher   | freeze_cross  | freeze_patch | -0.0260 | -0.0450 | -0.0049 |                1 |
| teacher   | freeze_fusion | baseline     |  0.0211 |  0.0059 |  0.0364 |                4 |
| teacher   | freeze_fusion | freeze_patch |  0.0004 | -0.0109 |  0.0118 |                2 |
| teacher   | freeze_inputs | baseline     |  0.0254 |  0.0089 |  0.0409 |                4 |
| teacher   | freeze_inputs | freeze_patch |  0.0047 | -0.0028 |  0.0124 |                3 |

## Controlled implementation

Low-rank W0 and b0 equal the common epoch5 projection and remain exactly fixed. Rank16 A/B have28672 trainable weights, scale1, A Kaiming-uniform and B zero initially. The initial prediction function was checked against the common checkpoint. Unaffected Adam moments are retained; A/B start with fresh moments. Thus rank restriction changes parameterization, optimizer geometry and regularization as well as parameter count. It is not a pure count intervention.

Teacher freezes target CT group encoders, external Query mapping, internal Cross-Attention parameters, fusion head, or both first PA/CT input mappings. The joint epoch5 teacher is reused from test42 and originally started from new downstream weights. No trained unimodal weights initialize this teacher. Cox+10PAMT Top2, lr1e-4, coupled WD5e-4, dropout.25, merged-tail Cox32 remain unchanged. Frozen parameters remain exactly equal, dropout stays active and gradients flow through frozen layers. Changing upstream inputs can change a frozen module’s outputs. All branches match their saved common patient-order hashes and initial risk predictions.

## Interpretation

Compare each intervention with both the overtrained baseline and its epoch5 result, including EE/EC and36/60m AUC. Recovering late performance does not show superiority to early stopping or a new best teacher. A freeze effect identifies a restriction on joint optimization, not a unique biological or module-level root cause. Low rank need not preserve all useful pretrained information. No configuration is copied into the main method automatically.

Single seed, repeated cohort exploration, multiple nominal contrasts without multiplicity correction. Patient bootstrap is conditional on fixed fitted models and omits training/selection uncertainty. Pathology checkpoint continuation is a unimodal diagnostic only, not the proposed teacher/student initialization.
