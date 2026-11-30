# Risk-recovery controls and Epoch5 module interventions

Independent diagnostic experiment; main training and data splits are unchanged.

## Risk recovery controls

On the same v8 five folds and CT413 inputs, add the two missing controls to test40:

- Ridge regression CT → in-sample CT baseline risk (self-distillation control).
- Ridge-Cox CT → observed DFS (linear/nonlinear model diversity control).

Use the same train-only StandardScaler, fixed alpha grid1…100000, three internal
folds, numerical failure rules and risk calibration as test40. Regression selects
alpha by target MSE; Cox selects it by C-index. Combine each predictor with the
existing CT baseline using a predeclared equal average of train-standardized
risks. Reuse test40 PA/fusion recoveries without changing them. Compare recoveries
alone and averages, and calculate paired patient-bootstrap intervals conditional
on the fixed models (no training/selection uncertainty). No fusion weights are
selected on outer validation. These are diagnostic ensembles, not a new student.

## Module intervention

Raw EAGLE Top25 Virchow2 CLS1280 → ordinary ABMIL. For each outer fold, start
from new weights, train five epochs, then fork the identical model, Adam moments
and CPU/CUDA RNG state into four branches:

| Arm | Frozen after epoch5 | Updates |
| --- | --- | --- |
| baseline | none | all modules |
| freeze_patch | compression1280→512 | attention, post512→256, risk head |
| freeze_attention | attention512→128→1 | compression, post, risk head |
| freeze_post | post_compression512→256 | compression, attention, risk head |

Risk head256→1 remains trainable in every branch. Frozen means parameters stay
constant; dropout remains active during training. Freeze-Attention does **not**
fix its patient weights when its input projection changes. No `no_grad` around
frozen layers: gradients still propagate to trainable upstream layers.

Preserve Adam states rather than resetting the optimizer at the fork. Same seed123,
full fixed Top25 bags, one patient per forward, merged-tail Cox32, lr1e-4,
WD5e-4, dropout.25, no scheduler/early stopping. Continue to fixed total epoch30;
evaluate in `eval()` at epochs5/10/20/30, preserving RNG during all evaluations.
All four arms get identical patient orders and dropout RNG streams. Compare the
fixed epoch30 endpoint to the matched baseline. Epoch5/30 baseline risks must
reproduce test40's fixed-budget trajectory. Local checkpoints retain the shared
epoch5 and each endpoint. This is a unimodal diagnostic only, not teacher/student
initialization from a comparison baseline.

## Interpretation and publication

Existing source risk models used outer-validation checkpoint selection; targets
are in-sample and the cohort has been repeatedly explored. Inner CV here selects
only the linear reader, not fully cross-fitted teacher targets. No information
upper bound or causal module contribution is claimed. A freeze effect changes
the joint optimization process; it does not prove a unique overfitting root cause.
This experiment does not build the proposed dual-branch student before checking
the controls.

`launch.py` runs the two studies concurrently in the background (module study on
GPU). `status.json`/`suite.log` track progress. On success, `finish.py` recomputes
all metrics and publishes only source, configuration, aggregate CSV/JSON and the
report. No images, logs, weights, patient risks or embeddings are pushed. Any
failed job or check prevents publication.
