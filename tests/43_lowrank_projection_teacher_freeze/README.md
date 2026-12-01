# Low-rank projection updates and teacher module interventions

Prespecified diagnostics, separate from the main flow. Same saved v8 folds,
721 patients / 251 DFS events, seed123 and raw EAGLE Top25 Virchow2 CLS1280.

## Pathology low-rank residual

Reuse test41's common epoch5 model/Adam/RNG. Replace only the first Linear with
`Wx+b = W0x+b0 + B(Ax)`, rank16, scale1. W0 and b0 are fixed buffers copied
from that same epoch5 projection. A is Kaiming-uniform, B starts zero, so the
initial prediction function matches the common checkpoint. Only A/B (28672
projection weights), attention, post-compression and risk head continue training.
The new factors have fresh Adam moments; all unaffected parameter moments are
retained. Same lr1e-4, coupled WD5e-4, ReLU/dropout.25 and merged-tail Cox32.
No extra loss. Rank16 is fixed before running, not validation selected.

Compare fixed epoch30 and trajectory5/10/20/30 against unchanged test41 full-
update and frozen-projection controls. Rank restriction changes parameterization
and optimization as well as degrees of freedom; it is not a pure parameter-count
causal test. This checkpoint reuse is a unimodal diagnosis, not teacher/student
initialization.

## Teacher single-module freezes

Reuse the common epoch5 **jointly trained teacher** checkpoint from test42. Its
downstream modules started anew; no trained unimodal weights enter this teacher.
Keep Cox+10 PAMT Top2. Add these five branches after epoch5:

| Arm | Frozen parameter tensors |
| --- | --- |
| freeze_ct | ct_encoders (seven Radiomics group mappings to256) |
| freeze_query | pa_projection (512→256 query mapping) |
| freeze_cross | coattn internal Q/K/V and output projections |
| freeze_fusion | fusion network, including LayerNorm affine parameters |
| freeze_inputs | pa_branch.compression1280→512 plus ct_encoders |

Retain test42 baseline and pathology-compression-only freeze unchanged. Input
freeze does not freeze the additional Query projection. Attention cross_pool and
pathology post/attention stay trainable in every new branch. Dropout stays active.
Do not wrap frozen layers in no_grad: upstream trainable modules need gradients.
Each branch starts with exactly the same joint weights, Adam states and RNG, and
has the same patient order. Fixed total30 epochs; other settings are unchanged.

Primary comparisons use fixed epoch30; report Train/Val C-index, EE/EC,36/60m AUC
and trajectory. No rate, rank, freezing policy or endpoint is selected using Val.
Conditional patient bootstrap ignores training uncertainty and multiple testing;
the cohort is repeatedly explored. Rescue of an overtrained model does not imply
improvement over early stopping or a unique causal source of overfitting.

`launch.py` starts pathology and teacher jobs concurrently on GPU. Only after both
complete and metrics/checkpoints pass verification does publication run. Upload
only source/config/aggregate numerical tables/report; keep weights, patient risks,
features, images and logs local. Main model, training files and data stay intact.
