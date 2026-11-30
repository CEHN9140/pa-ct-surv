# v8 matched cosine Softmax versus balanced OT

EAGLE/CHIEF Top25, Virchow2 CLS1280, ordinary ABMIL without feature L2;413 Radiomics features in seven class tokens. Frozen public patch features; all downstream trainable modules newly initialized and jointly trained. No downstream unimodal initialization.

Only MHA weight computation changes. Internal projected Q/K are cosine normalized; V remains unchanged. Softmax control uses cosine/0.1. OT uses cost1-cosine with entropy epsilon0.1, uniform probability marginals a=1/25,b=1/7, log-domain Sinkhorn50..200 iterations and absolute marginal tolerance1e-4. Failure to meet tolerance stops the run. Row-conditional output weights are25P. Both readers retain the same MHA Q/K/V/output parameters, attention dropout0.25, downstream pooling and fusion. Marginal constraints describe weights before attention dropout (and eval weights), not individual dropout-masked training weights.

Fused Cox only; no alignment/OT auxiliary loss. GPU0; v8 saved5folds; Adam1e-4, WD5e-4, dropout.25, patient Cox groups32 with merged tail; max30epochs/patience10; validation C-index selects checkpoint. Train-fold-only Radiomics scaling; historical global prefilter remains exploratory. Existing PAMT-w10 teacher is a whole-pipeline performance reference, not the matched OT control.

Each mode is separately run with `run.py --mode ot` or `--mode softmax`. All logs/checkpoints/results remain here. For checkpoint reconstruction use OTTeacher and pass reader_mode/epsilon from run_config, together with the fold model_config. No teacher or student main-flow defaults change.

This is a feature-reader adaptation, not a reproduction of OT-CGN or a claim of spatial alignment. Uniform column marginals force equal aggregate use of seven CT classes; this assumption may help or harm DFS prediction.
