# Test68: learned vs uniform CT reader x PAMT

A/B reuse 10 audited model-folds; C/D are 10 fresh GPU fits. No downstream unimodal initialization.
A:cross/no PAMT; B:cross/Top4 lambda0.1; C:uniform/no PAMT; D:uniform/Top4 lambda0.1.
Uniform weights start at epoch1; preserve V/output projections and original per-query attention-weight dropout.
Uniform H is identical across queries in eval, but not necessarily in training because of attention dropout.
Token Concat+Max Pool, head256->128->1, same thesis optimizer and v8 folds. Outer Val first-best selection, not nested.

| Arm | Train C | Val C | AUC36 | AUC60 |
|---|---:|---:|---:|---:|
| A | 0.8487 | 0.7578 | 0.7945 | 0.7787 |
| B | 0.8649 | 0.7628 | 0.7946 | 0.7869 |
| C | 0.8144 | 0.7556 | 0.7955 | 0.7718 |
| D | 0.8558 | 0.7564 | 0.7837 | 0.7789 |

PAMT still uses pre-MHA Q/CT embeddings; internal MHA Q/K projections have no predictive role in uniform arms.
Archived B was selected in a 16-configuration search; this comparison is exploratory and does not account for that selection.
Similar final performance is not an equivalence proof. A positive D-C supports PAMT usefulness without learned reader weights, not a unique upstream causal mechanism.
No low-rank local interaction has been added in this factorial experiment.
