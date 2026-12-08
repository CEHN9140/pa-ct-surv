# Test71: Cross-Attention temperature training comparison

A: tau=1 (reused Test65 best PAMT); B: tau=1/16; C: tau=1/64.
PAMT Top4 lambda0.1 and its external dot-product temperature remain unchanged.
Same v8 five folds, Token Concat+Max Pool, head256->128->1, seed123. Ten fresh GPU fits; five baseline model-folds reused.
All new models jointly initialized from scratch; no project-trained unimodal checkpoints.
The only changed forward operation is SDPA scale=1/(sqrt(256)*tau). Attention dropout and Q/K/V gradients are preserved.

| Arm | Train C | Val C | AUC36 | AUC60 |
|---|---:|---:|---:|---:|
| A | 0.8649 | 0.7628 | 0.7946 | 0.7869 |
| B | 0.8897 | 0.7589 | 0.7889 | 0.7792 |
| C | 0.8374 | 0.7571 | 0.7891 | 0.7732 |

## Validation pair subgroups

| Arm | EE C | EC C |
|---|---:|---:|
| A | 0.6093 | 0.8113 |
| B | 0.6091 | 0.8062 |
| C | 0.6167 | 0.8014 |

## Selected-checkpoint validation attention

| Arm | Logit row std | Normalized entropy | Query attention cosine | H cosine | H centered energy |
|---|---:|---:|---:|---:|---:|
| A | 0.014958 | 0.999911 | 0.999935 | 0.999976 | 0.000028 |
| B | 0.304880 | 0.970771 | 0.981178 | 0.991846 | 0.009888 |
| C | 1.134234 | 0.781284 | 0.881955 | 0.943793 | 0.073449 |

All means average five fold-level values; EE/EC are descriptive comparable-pair metrics within folds.
Outer Val first-best epoch selection, not nested CV. Baseline PAMT configuration previously selected from16 arms; single seed and reused cohort; exploratory.
Increasing attention diversity is not itself evidence of prognostic gain. New training may compensate for temperature via changing Q/K norms.
Full training files, checkpoints and individual predictions remain local. No multiplicative interaction, extra normalization or student training.
