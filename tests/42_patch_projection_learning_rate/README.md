# Epoch5 Patch Compression learning-rate intervention

Two prespecified diagnostics on the unchanged v8 five folds (721 patients,
251 events), raw EAGLE Top25 Virchow2 CLS1280, ordinary ABMIL:

- Pathology Cox: reuse test41's exact common epoch5 checkpoint, Adam moments and
  RNG state. Add projection learning rates5e-5/1e-5/1e-6 through fixed epoch30.
  Retain the already completed test41 baseline1e-4 and freeze0 controls unchanged.
- Joint Radiomics PAMT teacher: initialize all downstream modules anew; train
  jointly for five epochs with Cox +10 PAMT Top2. Fork into projection rates
  1e-4/5e-5/1e-5/1e-6/0, preserving its own joint Adam moments and RNG. A zero
  rate here means `requires_grad=False` for the compression parameters. Neither
  teacher branch is initialized from any trained unimodal comparison model.

Only `mil.compression` (pathology) or `pa_branch.compression` (teacher) changes
after epoch5. All other modules retain lr1e-4. This includes the teacher's
additional Q projection512→256, CT encoders, attention and fusion head. Adam,
coupled WD5e-4, dropout.25, merged-tail Cox32, seed123 remain fixed. No optimizer
reset, scheduler, early stopping or new loss. Frozen layers retain training-mode
dropout and upstream gradient propagation.

Record eval-mode full Train/Val at5/10/20/30, projection drift and component
losses. Primary comparison is fixed epoch30, without validation checkpoint/rate
selection. Each branch receives matching patient orders and dropout RNG streams.
No claim of beating early stopping follows from rescuing an overtrained model.
Single seed and repeatedly explored cohort; bootstrap intervals are nominal and
conditional on fixed model predictions, without retraining uncertainty.

The pathology warm checkpoint is a unimodal diagnostic, not teacher/student
initialization. These are tests only; main training files remain unchanged.
`launch.py` runs both studies concurrently on GPU and publishes only after all
folds and metric replay pass. Only source, configuration, aggregate tables and
report are uploaded. Weights, patient predictions, logs and images stay local.
