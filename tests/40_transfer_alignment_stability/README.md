# Transfer, alignment and temporal representation diagnostics

Three prespecified analyses on the saved v8 five folds (721 patients, 251 events):

1. CT Radiomics → pathology/fusion risk: Ridge regression, inner three-fold
   selection by target MSE. Report held-out target recovery and DFS discrimination.
   A fixed equal average with the separately standardized CT baseline is a
   descriptive conditional-value control; no validation-selected fusion weight.
2. Frozen dot/PAMT teachers: matched Ridge-Cox probes of PA256, guided CT256,
   concatenated512, and attention/alignment descriptors. Compare prognosis readout
   with alignment strength. No new teacher/student architecture or feature MSE.
3. Fixed epoch5 versus epoch30 EAGLE Top25 ABMIL: replay the existing test35
   trajectory, extract pool512 and post256; compare original heads and identical
   low-capacity Cox probes. No early stopping or validation-selected checkpoints.

All probe transforms and hyperparameters use outer training rows only. The fixed
representations were themselves label trained; inner probe CV is **not** fully
nested retraining of the encoders. Existing teacher checkpoints were selected on
outer validation, and the cohort has been repeatedly explored. These are frozen
diagnostics, not unbiased estimates of a newly selected pipeline. Global X-only
Radiomics filtering is inherited. R² is model-dependent recoverability, not a
fraction of biological information; residuals are not necessarily pathology-only.

Epoch replay uses seed123, raw EAGLE Top25 1280-dimensional features, ordinary
ABMIL, Adam1e-4, WD5e-4, dropout0.25, merged-tail Cox32, fixed30 epochs. It starts
from new weights and does not initialize a teacher/student from unimodal weights.
Only these five diagnostic trajectories are trained; teacher modules stay frozen.

Run `launch.py` with the repository Python environment and CUDA available.
`suite.log` records progress. After all three analyses and numerical verification
complete, publication includes only source, configuration, aggregate numerical
tables and report. Checkpoints, feature caches, patient predictions, images and
logs stay local. A failed analysis prevents automatic publication.

Numerically failed Cox candidates (overflow, nonconvergence, singular solves) are
recorded and excluded unless all three inner fits succeed. If the selected full
training refit fails, try the next inner-ranked converged candidate. The alpha
grid is unchanged; no outer validation results determine numerical fallback.
If none succeeds, stop without publication. `launch.py --resume` resumes a failed
run from complete saved folds and feature caches; it does not repeat those folds.
