# Unified final validation

Fixed v8 outer folds and fixed internal FIT/STOP across seeds123/456/789; no new method/weight search. Tables compare complete pipelines. Ridge readers are deterministic and shared across seeds; student_no_kd is the identical CT baseline, not an extra trained model. Do not interpret15 seed-fold cells as independent patients.

## Validation C-index: each entry is a five-fold mean

| method          |    123 |    456 |    789 |   seed_mean |   seed_SD |
|:----------------|-------:|-------:|-------:|------------:|----------:|
| ct_deepsurv     | 0.7013 | 0.7075 | 0.6877 |      0.6988 |    0.0101 |
| ct_ridge        | 0.7224 | 0.7224 | 0.7224 |      0.7224 |    0.0000 |
| pa_abmil        | 0.7321 | 0.7310 | 0.7314 |      0.7315 |    0.0006 |
| pa_ridge        | 0.7323 | 0.7323 | 0.7323 |      0.7323 |    0.0000 |
| risk_average    | 0.7456 | 0.7472 | 0.7354 |      0.7428 |    0.0064 |
| student_kl      | 0.7098 | 0.7151 | 0.7025 |      0.7091 |    0.0064 |
| student_mse     | 0.7073 | 0.7191 | 0.7088 |      0.7117 |    0.0064 |
| student_no_kd   | 0.7013 | 0.7075 | 0.6877 |      0.6988 |    0.0101 |
| student_self_kl | 0.7093 | 0.7034 | 0.6811 |      0.6980 |    0.0149 |
| teacher_cross   | 0.7338 | 0.7369 | 0.7393 |      0.7367 |    0.0027 |
| teacher_pamt    | 0.7340 | 0.7217 | 0.7381 |      0.7313 |    0.0085 |

## Paired stability: seed-level five-fold mean differences

| method          | reference       |   delta_mean |   seed_delta_sd |   min_seed_delta |   max_seed_delta |   positive_seeds |   seeds |
|:----------------|:----------------|-------------:|----------------:|-----------------:|-----------------:|-----------------:|--------:|
| ct_deepsurv     | ct_ridge        |      -0.0236 |          0.0101 |          -0.0347 |          -0.0149 |                0 |       3 |
| pa_abmil        | pa_ridge        |      -0.0007 |          0.0006 |          -0.0013 |          -0.0002 |                0 |       3 |
| risk_average    | pa_abmil        |       0.0112 |          0.0064 |           0.0040 |           0.0162 |                3 |       3 |
| student_kl      | ct_deepsurv     |       0.0103 |          0.0039 |           0.0077 |           0.0147 |                3 |       3 |
| student_kl      | ct_ridge        |      -0.0133 |          0.0064 |          -0.0199 |          -0.0073 |                0 |       3 |
| student_kl      | student_mse     |      -0.0026 |          0.0046 |          -0.0063 |           0.0025 |                1 |       3 |
| student_kl      | student_self_kl |       0.0112 |          0.0105 |           0.0005 |           0.0213 |                3 |       3 |
| student_mse     | ct_deepsurv     |       0.0129 |          0.0076 |           0.0060 |           0.0211 |                3 |       3 |
| student_self_kl | ct_deepsurv     |      -0.0009 |          0.0078 |          -0.0066 |           0.0080 |                1 |       3 |
| teacher_cross   | pa_abmil        |       0.0051 |          0.0031 |           0.0017 |           0.0078 |                3 |       3 |
| teacher_cross   | risk_average    |      -0.0061 |          0.0086 |          -0.0118 |           0.0038 |                1 |       3 |
| teacher_pamt    | risk_average    |      -0.0115 |          0.0141 |          -0.0255 |           0.0027 |                1 |       3 |
| teacher_pamt    | teacher_cross   |      -0.0054 |          0.0085 |          -0.0152 |           0.0002 |                1 |       3 |

No significance claim follows from3seeds. Teacher/student targets are in-sample; source and student share the innerSTOP pipeline tuning, but Outer Val never selects epochs. This cohort has been repeatedly explored; existing whole-cohort X-only CT filtering remains. No baseline weights initialize teachers or students; CT-self is a prediction-only diagnostic control. Complete stage predictions/checkpoints stay local.
