# Early optimizer-step diagnostics for v8 pathology

EAGLE/CHIEF Top25 Virchow2 CLS features, ordinary ABMIL, no feature L2. Saved v8 five folds, seed123, Adam1e-4/WD5e-4/dropout.25/Cox group32 with merged tail. Model initializes anew; fixed public patch embeddings. No main-flow modifications.

Evaluate Epoch0 before any update; first-epoch updates1/2/4/8/12 and epoch end; every subsequent epoch end through fixed epoch30. No early stopping or validation-driven checkpoint selection. At each snapshot both full Train and Val are inferred in eval/no_grad mode with fixed EAGLE bags; CPU/CUDA RNG states are restored so diagnostics do not change subsequent sampling/dropout. All paired-order statistics are within each fold/split; EE=event-event, EC=event-censor, EE_gap24=event-event observed time gap>24months. Tied risk credit0.5 with1e-8 tolerance; event/event time ties excluded and same-time event/censor included consistently with Harrell C.

Snapshots save all patient risk predictions, C-index, whole-split event-averaged Cox loss, risk mean/SD, EE/EC scores and comparable-pair counts. Final checkpoints and every epoch's training patient orders are saved here. Both Train and Val loss use the same whole-split formula, but risk-set sizes differ, so absolute loss levels should not be interpreted as directly comparable difficulty; within-split trajectories are the focus. Outputs include trajectory.csv/trajectory_mean.csv and a trajectory plot.

Epoch0 high performance from one random seed does not prove useful random-head risk information; chance and model inductive bias remain possible. This is an exploratory diagnostic on a repeatedly inspected cohort, not an independent performance claim.

Run on GPU: `.radiomics_env/bin/python -u tests/35_pathology_early_steps/diagnose.py`
