# Test65: Token Concat + Max Pool with PAMT

80 fresh GPU fits, 5 reused no-PAMT folds; same v8 folds, architecture and thesis optimizer.
PAMT raw-dot topK sum before internal MHA projections; all 7 CT tokens remain in forward.
TopK changes target mass and loss scale. Outer Val chooses first-best checkpoint; exploratory, not nested.

| Arm | Train C | Val C | AUC36 | AUC60 | Delta Val C vs no PAMT |
|---|---:|---:|---:|---:|---:|
| no_pamt | 0.8487 | 0.7578 | 0.7945 | 0.7787 | +0.0000 |
| k1_w0.1 | 0.8671 | 0.7608 | 0.7920 | 0.7832 | +0.0030 |
| k1_w1 | 0.8426 | 0.7601 | 0.7940 | 0.7794 | +0.0023 |
| k1_w5 | 0.8369 | 0.7533 | 0.7951 | 0.7705 | -0.0044 |
| k1_w10 | 0.8387 | 0.7510 | 0.7948 | 0.7689 | -0.0068 |
| k2_w0.1 | 0.8610 | 0.7626 | 0.7933 | 0.7830 | +0.0048 |
| k2_w1 | 0.8524 | 0.7602 | 0.7889 | 0.7816 | +0.0024 |
| k2_w5 | 0.8206 | 0.7569 | 0.7846 | 0.7802 | -0.0009 |
| k2_w10 | 0.7995 | 0.7526 | 0.7854 | 0.7771 | -0.0051 |
| k4_w0.1 | 0.8649 | 0.7628 | 0.7946 | 0.7869 | +0.0050 |
| k4_w1 | 0.8565 | 0.7565 | 0.7858 | 0.7751 | -0.0013 |
| k4_w5 | 0.8172 | 0.7482 | 0.7813 | 0.7658 | -0.0096 |
| k4_w10 | 0.8101 | 0.7454 | 0.7786 | 0.7641 | -0.0124 |
| k7_w0.1 | 0.8544 | 0.7577 | 0.7870 | 0.7799 | -0.0001 |
| k7_w1 | 0.7920 | 0.7414 | 0.7788 | 0.7594 | -0.0164 |
| k7_w5 | 0.7822 | 0.7356 | 0.7751 | 0.7527 | -0.0222 |
| k7_w10 | 0.7800 | 0.7345 | 0.7740 | 0.7515 | -0.0233 |

Selecting the best configuration from this repeatedly analyzed cohort does not establish superiority.
