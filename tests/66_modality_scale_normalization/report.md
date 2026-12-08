# Test66: modality-scale normalization

20 fresh GPU fits; v8 five folds; Token Concat + Max Pool; Cox only. No affine normalization parameters.
A:none; B:attention input LN only; C:concat LN only; D:both. Direct pathology concat uses raw Q until optional concat LN.
Head 256->128->1. Same thesis optimizer, epoch/patience and Outer Val first-best selection; not nested.

| Arm | Train C | Val C | AUC36 | AUC60 |
|---|---:|---:|---:|---:|
| A | 0.8487 | 0.7578 | 0.7945 | 0.7787 |
| B | 0.8378 | 0.7519 | 0.7815 | 0.7705 |
| C | 0.8508 | 0.7543 | 0.7829 | 0.7739 |
| D | 0.8624 | 0.7543 | 0.7763 | 0.7797 |

A exactly reproduces Test64 no-PAMT metrics. Norm/response summaries are patient-mean token-L2 values, not causal importance.
Response W_P Q and W_C H exclude shared bias and precede ReLU/Max; scale balance does not imply predictive balance.
Input masks zero standardized CT or raw PA features; fusion-path masks zero direct PA or guided CT just before concat.
CT masking retains learned biases; PA masking removes its direct and query roles. These frozen distribution-shift interventions do not prove clinical absence of information.
Independent references reuse thesis PA/CT baselines with the same v8 split but different downstream architectures; not matched-capacity controls. No baseline weights initialize these teachers.
All four arms and this cohort are exploratory; no automatic PAMT expansion.
