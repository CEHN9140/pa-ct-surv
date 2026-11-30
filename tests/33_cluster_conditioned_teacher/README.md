# Cluster-conditioned UNI / Radiomics teacher

Isolated scheme 2 experiment. Each WSI uses the validated existing 8-cluster cache (L2 copy used only for clustering). Each cluster supplies up to 25 raw UNI1024 patches; training resamples per epoch, all evaluation uses deterministic epoch-0 samples. Padding has an explicit mask. Empty clusters are excluded.

Shared modules across clusters: UNI1024→512; ordinary ABMIL attention512→128→1 and post projection512→256; patch Query512→256; single-head cross-attention to seven Radiomics class tokens256; CT response attention pooling; concat(pathology256, guided CT256)→256. Attention pooling across the eight fused representations feeds a 256→128→1 risk head. No cluster ID embeddings. Cluster labels are per-WSI feature patterns, not verified tissue types.

Only fused Cox loss is optimized. The three trainer outputs repeat the fused risk solely for compatibility; auxiliary CT/PA coefficients are zero, so their logged losses are placeholders, not unimodal branch performance.

Saved v8 five folds, seed123, Adam1e-4, WD5e-4, dropout.25, Cox group32 (merged tail), max30 epochs, patience10; outer validation selects epoch. Fold-training-only Radiomics scaling; reusable globally prefiltered413 features retain historical exploratory limitations. All trainable modules initialized anew; no project unimodal checkpoint. All outputs remain in this directory.

Run from repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg .radiomics_env/bin/python -u tests/33_cluster_conditioned_teacher/run.py
```

This experiment changes pathology input and fusion relative to EAGLE Top25; comparison with EAGLE is a whole-pipeline comparison. A matched scheme-1 control would be needed to isolate grouped fusion benefits.

GPU run requires CUDA and uses the `_cuda` output tag. The interrupted CPU run is preserved separately and is not included in the GPU results.

## Full-patch evaluation variant

`run.py --full_eval` retrains all five folds with the identical per-cluster training sampler, but validates and finally evaluates on every patch within each WSI cluster. Variable-length groups are padded only to the largest group in that patient and masked. Evaluation processes one patient at a time, retaining whole-fold metric computation. Selection uses full-patch validation C-index; outputs use the `_cuda_fulleval` suffix. This is a separately selected training run, not retrospective re-evaluation of the fixed-subset-selected checkpoint. No trainable layer shapes change.
