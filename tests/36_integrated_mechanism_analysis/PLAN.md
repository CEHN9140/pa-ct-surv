# Integrated mechanism analysis plan

Goal: test the attachment's three priorities with controlled, independent changes; do not combine all changes into a single model.
Architecture: reuse v8 training and completed test33/34/35 references; all new outputs live here. Newly initialized downstream modules, no project-trained unimodal initialization. Fixed public patch features.

1. Reuse test35 completed Epoch0/early-step fixed-eval trajectories; summarize early/late Train/Val and EE/EC.
2. Train hierarchical UNI pathology (shared within-cluster attention then across-cluster attention); train a teacher using those eight learned morphology representations as CT queries. Both use train-per-cluster25, eval-all, same v8 protocol. Per-WSI clusters are feature patterns, not tissue labels.
3. Reuse test34 matched cosine Softmax/balanced OT; add unbalanced OT with fixed epsilon0.1, marginal KL penalty rho1, conditional row normalization. No new alignment loss.
4. Diagnose existing teachers on raw PA / external query / internal Q,K: norms, query cosine, attention-row cosine, CT-key norm vs column mass; CT permutation response. No semantic correspondence labels inferred.
5. Four student arms at lambda10: centered MSE; KL(T8) with KD list128; KL(T8) with full training-fold KD list; KL(T8,list32) gradient-matched to raw MSE at risk-output level. Cox always uses original32 merged-tail batches. Extra KD patients are sampled only from the fold training pool and forwarded with gradients. Extra draws have isolated dropout RNG to avoid altering current-batch future RNG; extra compute/supervision exposure remain differences.
6. Verify train/val labels, no overlap, 721 unique OOF, all C-index/AUC recomputed. Aggregate all comparisons and plots into one report. No changes based on outer validation beyond historical epoch selection.
7. Only after all jobs and verification complete: stage this experiment plus required test33/34/35 source and small completed summary files, exclude weights, features, patient predictions/orders, commit and push. Preserve all unrelated edits.

GPU jobs run concurrently. Any failure prevents completion/push. No claim that these diagnostics prove the unique cause of generalization limits.
