# Test64: three fusion designs x three token pooling methods

45 fresh GPU fits. Same v8 five folds and thesis optimizer settings. Fused Cox only.
Pooling is across 25 tokens, retaining 256 channels. ABMIL denotes plain attention pooling, not gated attention.
MLP risk heads: 512->256->128->1 for separate pooling, 256->128->1 otherwise; hidden LayerNorm/ReLU/Dropout0.25.
Outer Val selects first-best epoch; not nested. Existing global X-only Radiomics filtering retained.

| Arm | Train C | Val C | AUC36 | AUC60 |
|---|---:|---:|---:|---:|
| separate_mean | 0.8576 | 0.7540 | 0.7908 | 0.7786 |
| separate_max | 0.8785 | 0.7563 | 0.7891 | 0.7771 |
| separate_abmil | 0.8209 | 0.7498 | 0.7864 | 0.7708 |
| token_concat_mean | 0.8862 | 0.7550 | 0.7926 | 0.7800 |
| token_concat_max | 0.8487 | 0.7578 | 0.7945 | 0.7787 |
| token_concat_abmil | 0.8422 | 0.7504 | 0.7913 | 0.7776 |
| residual_mean | 0.8492 | 0.7512 | 0.7865 | 0.7730 |
| residual_max | 0.9188 | 0.7539 | 0.7871 | 0.7762 |
| residual_abmil | 0.8505 | 0.7505 | 0.7939 | 0.7681 |

Within each fusion design pooling is the main change; across fusion designs parameter counts differ.
Selecting the largest mean from nine exploratory arms is not independent validation of superiority.
