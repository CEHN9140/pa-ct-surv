# Integrated pathology, multimodal interaction and student supervision diagnostics

Read PLAN.md for the fixed comparisons. New runs: hierarchical UNI pathology; eight morphology-token-query teacher; unbalanced-OT EAGLE/Radiomics teacher; centered-MSE student; KL(T8) students with KD lists128/full; KL(T8,list32) matched to raw-MSE output-gradient norm. All use v8 five folds, seed123, Adam1e-4, WD5e-4, dropout.25, batch/Cox group32, max30epochs/patience10 and outer validation C-index selection. No project-trained unimodal initialization, no feature-alignment loss. Public patch features remain fixed.

The hierarchy models reuse test33 validated per-WSI clusters; training samples up to25 per cluster, evaluation covers all patches. PA-only removes CT/query/fusion modules and uses shared hierarchical pooling. The hierarchical teacher first forms eight256-dimensional pathology representations, then uses them as CT queries, fuses each pathology/CT pair and pools across groups. This differs from test33 which queries CT with individual patches. As per-WSI clusters have arbitrary order, all groups share parameters and group pooling is permutation invariant.

UOT solves cost1-cos + epsilon KL(P||a*b) + rho KL(P1||a) + rho KL(P^T1||b), with epsilon0.1/rho1, log-domain fixed-point convergence. Conditional row normalization creates feature-reader weights. This does not guarantee biological correspondence.

Student Cox remains on the original merged-tail32 batch. Large-list KL adds other fold-training patients with gradients, includes the original current batch exactly once, and uses their teacher risks/time/event. Extra-forward dropout RNG is isolated; added supervision exposure/compute and KD anchor weights remain changes. Centered MSE subtracts each current batch's mean independently from teacher/student. Gradient-matched KL uses the detached ratio of raw-MSE vs KL gradients w.r.t. current risk output, capped100. This is not network-gradient matching.

Read-only analysis reuses completed test35 Epoch0/step trajectories and evaluates four existing teachers (dot/PAMT10/cosineSoftmax/balancedOT) on their validation folds. It measures feature/query/attention similarities, internal Q/K norms and norm-attention associations, and five deterministic within-fold CT permutations. No new tissue labels are inferred.

Launch on GPU:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 .radiomics_env/bin/python -u tests/36_integrated_mechanism_analysis/launch.py
```

All child jobs must exit successfully before finish.py runs. It recomputes every new fold C-index/AUC, validates cohort identities/labels/splits and721 unique OOF patients, then writes comparison_summary.csv and report.md. Publication runs only after verification, refuses any unrelated staged changes, excludes checkpoints/features/patient predictions/intermediate per-step outputs and files>1MiB, and pushes this suite plus its required test33/34/35 sources and small result summaries. Unrelated changes remain untouched. A failed push leaves a local commit; publication.json is written only after successful push.
