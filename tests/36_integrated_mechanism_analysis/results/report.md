# Integrated mechanism analysis

All new training completed on the saved v8 five folds. Single seed123, outer validation selects epoch. These are exploratory internally selected comparisons, not independent proof of improvement.

## Training comparisons

| model | train_cindex | val_cindex | auc_36m | auc_60m |
|---|---|---|---|---|
| hierarchy_pa | 0.8048 | 0.7404 | 0.7892 | 0.7585 |
| hierarchy_teacher | 0.8304 | 0.7419 | 0.7882 | 0.7687 |
| unbalanced_ot | 0.8488 | 0.7562 | 0.7964 | 0.7778 |
| centered_mse | 0.7466 | 0.7325 | 0.7708 | 0.7521 |
| kl128 | 0.7346 | 0.7281 | 0.7656 | 0.7502 |
| klfull | 0.7390 | 0.7267 | 0.7626 | 0.7481 |
| kl_matched | 0.7412 | 0.7293 | 0.7673 | 0.7516 |
| UNI_full_PA | 0.8212 | 0.7452 | 0.7856 | 0.7627 |
| group_patch_query_teacher | 0.8234 | 0.7443 | 0.7947 | 0.7656 |
| cosine_softmax | 0.8963 | 0.7587 | 0.7907 | 0.7815 |
| balanced_ot | 0.8576 | 0.7568 | 0.7954 | 0.7807 |
| student_KL32_T8 | 0.7499 | 0.7289 | 0.7665 | 0.7500 |
| student_MSE32 | 0.7562 | 0.7316 | 0.7720 | 0.7499 |

## Epoch0 and early/late fixed-model learning

| split | initial_c | step1_c | epoch1_c | last_c | initial_ee | epoch1_ee | last_ee | initial_loss | epoch1_loss | last_loss |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 0.5084 | 0.6488 | 0.7360 | 0.9696 | 0.5095 | 0.5961 | 0.8833 | 5.9061 | 5.6337 | 3.6271 |
| val | 0.5060 | 0.6409 | 0.7184 | 0.6919 | 0.5082 | 0.5880 | 0.5559 | 4.5237 | 4.2960 | 6.5442 |

Full trajectories include epoch1 updates1/2/4/8/12/end and every later epoch. High random-head Epoch0 performance is not proof of a causal prognostic feature.

## Query-space diagnostics

| model | raw_pa_cos | external_query_cos | internal_query_cos | attention_row_cos | q_norm | k_norm | key_norm_column_mass_spearman | dot_logit_sd | attention_normalized_entropy |
|---|---|---|---|---|---|---|---|---|---|
| dot | 0.6539 | 0.8998 | 0.9430 | 0.9995 | 4.9737 | 4.0238 | 0.2476 | 0.1559 | 0.9891 |
| ot | 0.6539 | 0.8080 | 0.8177 | 0.9605 | 2.0726 | 4.0179 | -0.0006 | 0.0279 | 0.9897 |
| pamt10 | 0.6539 | 0.7940 | 0.8670 | 0.9999 | 1.7382 | 3.9031 | -0.1316 | 0.0485 | 0.9990 |
| softmax | 0.6539 | 0.8015 | 0.8394 | 0.9596 | 2.5069 | 4.0462 | 0.0104 | 0.0624 | 0.8357 |

Cosines are descriptive, not tissue labels. The logged dot-logit SD is a counterfactual raw projected dot-product statistic for normalized readers; it is not their actual cosine/epsilon logit scale. High query similarity alone does not prove lack of useful task information. Norm/mass correlations are not causal effects.

## CT permutation

| model | paired_cindex | permuted_cindex | delta | risk_rmse |
|---|---|---|---|---|
| dot | 0.7547 | 0.7180 | -0.0367 | 0.8426 |
| ot | 0.7568 | 0.7218 | -0.0351 | 0.8603 |
| pamt10 | 0.7570 | 0.6764 | -0.0806 | 1.1150 |
| softmax | 0.7587 | 0.6901 | -0.0686 | 1.3624 |

Five fixed-seed within-validation-fold CT permutations per model; repeated permutations are not independent patients. Performance drops support use of paired CT but do not prove biologically complementary information.

## Interpretation boundaries

- Hierarchical PA versus existing full-UNI PA also changes sampling/aggregation. Hierarchy teacher versus hierarchy PA is the closest new within-suite CT addition comparison. Morphology labels are per-WSI clusters, not validated tissue classes.
- The eight morphology queries are learned through final Cox; no additional tissue/DFS patch labels exist.
- Unbalanced OT relaxes marginal penalties (rho1,epsilon0.1) then row-normalizes for feature aggregation. It is a distinct hypothesis, not a claim to reproduce OT-CGN. Uniform balanced OT followed by mean query pooling can collapse to the mean V; the existing baseline uses learned pooling, not a mandatory uniform mean.
- Larger KD lists use additional differentiable training-patient forwards while Cox uses the original32 groups. Extra computation, additional patient exposure and changed KD event weighting remain real changes.
- Gradient matching is at risk-output level to raw MSE with a safety cap100; it does not match all network parameter gradients. Centered MSE removes a batch mean and does not normalize scale. Teacher targets are same-fold in-sample teacher predictions, not OOF.
- No new feature-alignment loss was introduced: output distillation does not require hidden feature dimensions or spaces to match.
