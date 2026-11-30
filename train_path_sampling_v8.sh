#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.radiomics_env/bin/python -u train_v8.py --task pathology --pathology_features trident_uni --patch_sampling random --patch_count 128 &
random_pid=$!
.radiomics_env/bin/python -u train_v8.py --task pathology --pathology_features trident_uni --patch_sampling cluster --patch_count 128 &
cluster_pid=$!
failed=0
wait "$random_pid" || failed=1
wait "$cluster_pid" || failed=1
if [ "$failed" -ne 0 ]; then echo 'Sampling run failed; combined index not refreshed'; exit 1; fi
.radiomics_env/bin/python summarize_v8.py
