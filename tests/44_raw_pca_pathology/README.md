# Raw and fixed-PCA pathology aggregation controls

New unimodal diagnostic only. Main flow and saved v8 folds stay unchanged. Use
the same721 patients/251 events, **raw EAGLE Top25 Virchow2 CLS1280** bags; these
are not full-WSI UNI features. No L2 feature normalization.

| Arm | Before aggregation | Attention hidden | Post hidden |
| --- | --- | --- | --- |
| raw_direct | dropout only, retain raw1280 | 51 | 102 |
| fixed_pca | training-fold PCA1280→512, dropout | 128 | 256 |
| learned_projection | original Linear1280→512/ReLU/dropout | 128 | 256 |

A uses smaller attention/post widths to keep the **downstream trainable parameter
budget** within1% of B/C. It is not an identical-head comparison. B/C have exactly
the same downstream dimensions and initial weights at seed123; PCA has fixed
buffers rather than trainable projection parameters. PCA is centered but not
feature-standardized or whitened and has no ReLU afterwards: signed components
are retained. C includes its original ReLU. Thus B/C change both projection
training and coordinate/activation distributions, not just a single gradient flag.

PCA fits concatenated patches from outer-training patients only (each has25).
Randomized SVD512 components, random_state123, iterated_power4, n_oversamples20;
validation bags do not enter PCA. Save fit audit, explained variance and local
projection weights. No DFS labels are passed to PCA. Probe internal selection is
not needed because no dimension or hyperparameter is searched.

A/B start from new downstream weights and train fixed30 epochs: Adam1e-4,
coupled WD5e-4, dropout.25, one patient per forward, merged-tail Cox32, seed123.
Use no scheduler or early stopping. Record eval-mode full Train/Val at epochs
0/1/3/5/10/20/30, preserving sampler/dropout RNG during evaluation. C predictions
come unchanged from the matched test35 fixed30-epoch trajectory (already checked
against test40/41), so only ten new training fits are required.

Primary endpoint is epoch30, with epoch5 and the complete trajectory for context.
Recovering late performance is not beating early stopping. No conclusion about
the total DFS information in raw features follows from a single model comparison.
Single seed and a repeatedly explored cohort; paired patient-bootstrap intervals
are nominal, conditional on fixed models and exclude training/selection variation.
No D/PCA-adapter condition is started before examining A/B.

`launch.py` runs A/B concurrently on GPU, then verifies metrics and publishes only
source, config, aggregate numerical tables and report. No images/logs/weights/
patient predictions/features are uploaded. A failed fit or verification prevents
publication. No teacher or student is initialized from any unimodal model.
