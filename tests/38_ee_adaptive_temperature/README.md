# Three controlled follow-ups after test37

All downstream modules newly initialize; no project-trained unimodal checkpoints initialize teachers/students. Public extracted patch features remain fixed. Independent test directory; main-flow defaults unchanged.

## A: EE survival supervision

Same EAGLE Top25/Virchow2 CLS raw1280 features, ordinary ABMIL, saved v8 folds. Compare Cox+lambda*EE logistic ranking with lambda0/0.1/1. EE uses strictly earlier observed events versus later observed events, excludes event time ties and censored patients; mean over pairs in current32 merged-tail Cox group. No valid pairs -> differentiable zero. All other settings match: seed123, Adam1e-4/WD5e-4/dropout.25, max30epochs/patience10, Val C-index chooses checkpoint. Record loss components and final Train/Val EE/EC/EE gap>24months. Final metrics losses are whole-split Cox; per-epoch PA diagnostic losses include the EE term.

## B: Patient adaptive complementary risk fusion

EAGLE ABMIL and seven Radiomics CT tokens, pathology Query/CT KV attention retained. Guided CT responses are attention-pooled and mapped to CT risk; original pathology risk is preserved. Fused risk=(1-g)*PA_risk+g*guided_CT_risk. Gate is a512→64→1 sigmoid MLP from PA256/guidedCT256, initialized to g0.5. Compare frozen g0.5 versus learned gate with identical initial parameters. Both branches train jointly with fused Cox only. No PAMT, extra branch losses or trained unimodal initialization. This is a head/fusion change; compare primarily within-suite. Historical independently trained risk equal-fusion0.7569 and original teachers remain descriptive baselines. Gate values are not reliability probabilities and depend on branch risk scales.

## C: Temperature at fixed teacher/student/settings

PAMT-w10 teacher, DeepSurv student413→128→64→1, fixed KD lambda10/T² correction, current32 merged-tail risk sets; temperatures0.5/1/2/4/8. Retrain to measure actual parameter/output gradients, teacher risk-set normalized entropy and student EE/EC. Diagnostics use autograd.grad(retain_graph=True) without new forward/dropout draws and do not alter the normal backward (tested). All other v8 student hyperparameters unchanged. Final whole-fold Train/Val metrics use selected checkpoint eval predictions.

Ten runs × five folds, GPU parallel. launch.py waits for all jobs, then finish.py independently recomputes50 folds' C-index/AUC and checks labels/identities. Writes a unified comparison/report and gate diagnostics before committing/pushing only this directory's small artifacts. Any failure prevents push. Exclude checkpoints/features/patient predictions/files>1MiB. status.json reports jobs; publication.json is written only after successful push.

Run: `.radiomics_env/bin/python -u tests/38_ee_adaptive_temperature/launch.py`

Repeated use of v8 validation, seed123 only, and parameter selection remain exploratory limitations. EE pair counts are not independent sample counts. A difference does not prove the unique cause of the previous bottleneck.
