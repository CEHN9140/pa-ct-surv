# Test69: detached-attention gradient-path comparison

B: original learned attention; D: uniform from training start; E: learned attention forward with stop-gradient through weights.
All use PAMT Top4 lambda0.1, Token Concat+Max Pool, head256->128->1; same v8 folds and training settings.
E:5 fresh GPU fits. B/D:10 reused audited model-folds. No downstream unimodal initialization.
Detach internal projected Q/K before the same SDPA kernel; mathematically stop-gradient through attention probabilities.
Forward and dropout RNG equality verified on CPU/GPU before launch. Preserve Value, direct PA and pre-MHA PAMT gradients.

| Arm | Train C | Val C | AUC36 | AUC60 |
|---|---:|---:|---:|---:|
| B | 0.8649 | 0.7628 | 0.7946 | 0.7869 |
| D | 0.8558 | 0.7564 | 0.7837 | 0.7789 |
| E | 0.8613 | 0.7622 | 0.7945 | 0.7823 |

E internal Q/K projections do not receive prediction gradients (PAMT also uses pre-MHA features). Adam weight decay may still update their rows in the merged parameter.
Attention can change in E through upstream Q/CT embedding changes; this is not freezing the entire attention matrix.
Not a perfect decomposition of optimization causes. B was previously selected from16 candidates. Single seed, Outer Val first-best epoch; exploratory, not nested.
No extra local multiplicative interaction, normalization, hyperparameter search or student training added.
