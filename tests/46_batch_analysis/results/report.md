# Collection-batch diagnostics

Collection labels come from the saved source audit, not inferred hospitals or scanners. The one supplement case stays in DFS analyses; main batch classification uses720 patients.

| batch   |   n |   events |   event_fraction |   reverse_KM_followup_median |   DFS_12m |   at_risk_12m |   DFS_36m |   at_risk_36m |   DFS_60m |   at_risk_60m |
|:--------|----:|---------:|-----------------:|-----------------------------:|----------:|--------------:|----------:|--------------:|----------:|--------------:|
| 第一批  | 280 |       63 |           0.2250 |                      61.0000 |    0.9531 |           261 |    0.8647 |           217 |    0.7877 |           125 |
| 第二批  | 440 |      188 |           0.4273 |                      79.0000 |    0.8651 |           377 |    0.7096 |           289 |    0.6269 |           225 |
| 补充    |   1 |        0 |           0.0000 |                      42.3000 |    1.0000 |             1 |    1.0000 |             1 |    1.0000 |             0 |

| features     |   balanced_accuracy |   macro_F1 |
|:-------------|--------------------:|-----------:|
| ct_radiomics |              0.5727 |     0.5704 |
| e30_post     |              0.6279 |     0.6214 |
| e5_post      |              0.6900 |     0.6848 |
| eagle_mean   |              0.7429 |     0.7430 |
| uni_mean     |              0.8420 |     0.8419 |

PH tests on historical validation-selected risk are exploratory; reject/retain PH only cautiously, not from EE weakness alone. Figures and patient-level files remain local.
