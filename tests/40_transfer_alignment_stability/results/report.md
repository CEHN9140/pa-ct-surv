# Teacher transfer, alignment and temporal representation diagnostics

All three prespecified studies completed. Five saved v8 folds, 721 patients / 251 events. Five fixed-budget pathology trajectories were replayed; no new teacher or student was trained.

## CT recovery of teacher risks

| source   | split   |     r2 |   spearman |   rmse |
|:---------|:--------|-------:|-----------:|-------:|
| fusion   | train   | 0.7228 |     0.8718 | 0.5090 |
| fusion   | val     | 0.7338 |     0.8725 | 0.4859 |
| pa       | train   | 0.6030 |     0.7827 | 0.6296 |
| pa       | val     | 0.5335 |     0.7373 | 0.6613 |

| model                    |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:-------------------------|---------:|-------:|-------:|----------:|----------:|
| ct_baseline              |   0.7184 | 0.5850 | 0.7604 |    0.7527 |    0.7372 |
| fusion_ct_recovered      |   0.7288 | 0.6044 | 0.7679 |    0.7722 |    0.7465 |
| fusion_recovered_plus_ct |   0.7331 | 0.6020 | 0.7744 |    0.7741 |    0.7524 |
| fusion_source            |   0.7570 | 0.6159 | 0.8015 |    0.8034 |    0.7772 |
| pa_ct_recovered          |   0.7280 | 0.6107 | 0.7650 |    0.7740 |    0.7452 |
| pa_recovered_plus_ct     |   0.7339 | 0.6040 | 0.7748 |    0.7769 |    0.7546 |
| pa_source                |   0.7431 | 0.5888 | 0.7918 |    0.7858 |    0.7596 |

Ridge regression selected by inner target MSE estimates what a linear CT reader can recover. Low/negative held-out R² does not establish unobservable pathology information; it may reflect reader limitations, target noise or distribution differences. Recovered-risk + CT uses fixed equal averaging after training-only standardization, without validation weight tuning. This is a descriptive increment comparison, not a strictly cross-fitted learned fusion model.

## Prognosis readout of alignment and teacher representations

| model                |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:---------------------|---------:|-------:|-------:|----------:|----------:|
| dot_alignment        |   0.5738 | 0.5375 | 0.5853 |    0.5942 |    0.5792 |
| dot_cross            |   0.7131 | 0.5910 | 0.7515 |    0.7505 |    0.7357 |
| dot_joint            |   0.7417 | 0.5969 | 0.7873 |    0.7746 |    0.7617 |
| dot_pa               |   0.7302 | 0.5839 | 0.7764 |    0.7627 |    0.7465 |
| dot_risks            |   0.7538 | 0.6017 | 0.8018 |    0.7960 |    0.7712 |
| dot_risks_alignment  |   0.7515 | 0.5891 | 0.8027 |    0.7940 |    0.7741 |
| pamt_alignment       |   0.5610 | 0.5602 | 0.5612 |    0.5768 |    0.5703 |
| pamt_cross           |   0.7234 | 0.5946 | 0.7639 |    0.7590 |    0.7398 |
| pamt_joint           |   0.7423 | 0.5998 | 0.7873 |    0.7800 |    0.7615 |
| pamt_pa              |   0.7349 | 0.5986 | 0.7779 |    0.7715 |    0.7587 |
| pamt_risks           |   0.7538 | 0.6017 | 0.8018 |    0.7960 |    0.7712 |
| pamt_risks_alignment |   0.7414 | 0.5904 | 0.7890 |    0.7820 |    0.7586 |

The descriptors are external-Q/K PAMT Top2 loss, mean/max cosine and attention entropy. Descriptor risk correlation is not itself a DFS association. Separate regularized Cox probes test their prognosis readout, including an increment over PA/CT risk controls. A probe gain does not prove semantic alignment or biological correspondence; joint representation readout differs from the original nonlinear fusion head. PA branch risk heads inside fused teachers are not independently supervised baselines.

## Fixed epoch5 versus epoch30

| model          |   cindex |     EE |     EC |   auc_36m |   auc_60m |
|:---------------|---------:|-------:|-------:|----------:|----------:|
| e30_head       |   0.6919 | 0.5559 | 0.7349 |    0.7195 |    0.7081 |
| e30_pool_probe |   0.6894 | 0.5539 | 0.7322 |    0.7175 |    0.7048 |
| e30_post_probe |   0.6905 | 0.5528 | 0.7340 |    0.7190 |    0.7058 |
| e5_head        |   0.7407 | 0.5863 | 0.7895 |    0.7820 |    0.7591 |
| e5_pool_probe  |   0.7314 | 0.5667 | 0.7834 |    0.7715 |    0.7579 |
| e5_post_probe  |   0.7329 | 0.5765 | 0.7823 |    0.7769 |    0.7551 |

Both checkpoints come from the same new-initialized trajectory per fold. Replay predictions at both epochs were checked against test35. Pool512 and post256 receive identical inner-selected Ridge-Cox protocols; the original head is shown separately. A better late-feature probe than late original head would support a readout/optimization contribution, not a causal module decomposition. The probe also changes the loss optimizer and regularization; it cannot demonstrate all useful features have been exhausted.

## Interpretation limits

Numerical failures were excluded using training data only; the prespecified grid was unchanged.

|   fold | study     | model     |   alpha |   failed_inner_fits | refit_failure   |
|-------:|:----------|:----------|--------:|--------------------:|:----------------|
|      4 | alignment | dot_joint |  1.0000 |                   1 |                 |

Frozen teacher features and training targets are not OOF. Their source models used outer-validation checkpoint selection. Inner three-fold selection applies only to readout parameters; the source encoder is not retrained inside each probe fold. Consequently this is exploratory diagnosis on an extensively reused cohort, not fully nested confirmation or an information upper bound. Single-seed fold averages do not establish statistical superiority. The existing global X-only Radiomics filter is inherited. No feature MSE alignment, patch removal, or new method is selected from these results.
