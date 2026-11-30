# Independent branch preservation, gradient direction, and teacher-source transfer

This suite implements the parts of the attachment compatible with the standing AGENTS.md constraint: teacher/student modules must not initialize from this project's trained unimodal checkpoints. An asynchronous clarification was requested for attachment C/D warm-start diagnostic arms; they are not started without explicit approval. The newly initialized auxiliary arm is not mislabeled as D. Public fixed EAGLE Top25 Virchow2 features remain allowed. Existing unimodal predictions are comparison/distillation-source diagnostics only; they never initialize network weights.

## Joint training

A is the existing independently trained PA/CT standardized-risk-average baseline from test37 (no retraining).

New B: independent ordinary ABMIL pathology risk and independent DeepSurv413→128→64→1 CT risk, fused by equal standardized risk averaging and jointly trained from scratch. New auxiliary variant: B plus0.3 PA Cox+0.3 CT Cox. New residual variant: B plus a separately zero-initialized risk correction from pathology-query/CT-class-token KV cross attention. All branch information remains separately observable; CT's base risk does not depend on pathology. The residual adds pathology-guided CT interaction, not replacement of the independent CT base risk.

Calibration is training-only: prior to and after each epoch, recompute current PA/CT risk mean/SD on the complete training fold, store detached buffers (SD floor1e-3), and use them for fused predictions. Calibration inference preserves CPU/CUDA training RNG. Thus initial zero residual equals that run's new-initialized risk fusion, not the already trained unimodal baseline. Full joint baseline/aux/residual arms have identical initial base/cross parameters. Auxiliary losses use raw independent risks; fusion uses calibrated risks. All final branch Train/Val predictions stay local; their C-index, EE/EC and correlation summaries are published.

## Transfer and gradient conflict

Eight students:4teacher sources (CT,PA,independent risk average,PAMT-w10 cross teacher)×2losses (MSE,KL-T8), lambda10. Every source is calibrated using its matching training fold to mean0/SD1. Equal-risk teacher first averages individually standardized PA/CT risks, then normalizes the combined target. All sources use in-sample training predictions, while outer held-out patients are excluded from targets. Historical teacher checkpoints were validation-selected; these remain exploratory source comparisons. Students independently initialize from the same seed; CT-source self-distillation does not copy CT weights.

For each update record Cox/KD parameter-gradient cosine, negative fraction and both norms; gradient measurements retain the same forward graph and do not alter optimization (tested). Report early/middle/late relative thirds. Negative cosine is a local training conflict diagnostic, not proof of validation harm.

All runs: saved v8 five folds, seed123, Adam1e-4, WD5e-4,dropout0.25,batch32 merged tail,max30epochs/patience10,Val C-index selection. Main-flow defaults unchanged. Joint training uses vectorized32patients rather than historical per-patient forward calls, a documented stochastic-trajectory difference.

Run: `.radiomics_env/bin/python -u tests/39_joint_training_transfer/launch.py`

Eleven compatible runs,55model folds. Finish only after every job succeeds; recompute C-index/AUC/labels/coverage, report branch/teacher-source/gradient results, generate statistical heatmaps, then scoped commit/push. No weights, feature caches, patient predictions, or files>1MiB. Pending warm-start arms are not silently approved or included. Any failure prevents automatic publication.

## Explicitly authorized diagnostic C/D supplement

User answered "允许，仅作为诊断对照". launch_warm.py runs5outer-fold workers. Per outer fold, train PA and CT independently: internally select epochs using event-stratified80/20 FIT/STOP, then reinitialize/refit each on complete Outer Train for its selected budget (no Outer Val used). joint_warm_initial reports the calibrated independent risk average before joint updates. C and D start from the exact same resulting PA/CT states, reset Adam, then jointly fine-tune without/with0.3 branch Cox. No frozen encoders replace the proposed method. Warm-start arms are diagnostic only. Main finisher waits for all warm workers, verifies14prediction conditions/70folds and then publishes once. Total new fits:55original +20unimodal pretraining fits +10C/D fine-tunes; the5warm-initial conditions are inference only.

Publication correction: generated images and training logs stay local. Upload only experiment source/configuration, numerical result CSV/JSON and report; no PNG/KM/heatmaps or logs.
