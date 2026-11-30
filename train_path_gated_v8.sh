#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
common=(--task pathology --pa_model gabmil)
pids=()
.radiomics_env/bin/python -u train_v8.py "${common[@]}" &
pids+=("$!")
.radiomics_env/bin/python -u train_v8.py "${common[@]}" --pathology_features trident_uni &
pids+=("$!")
.radiomics_env/bin/python -u train_v8.py "${common[@]}" --pathology_features trident_uni --l2_normalize &
pids+=("$!")
.radiomics_env/bin/python -u train_v8.py "${common[@]}" --pathology_features trident_uni --patch_sampling random --patch_count 128 &
pids+=("$!")
.radiomics_env/bin/python -u train_v8.py "${common[@]}" --pathology_features trident_uni --patch_sampling cluster --patch_count 128 &
pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then echo 'Gated run failed; inspect individual logs'; exit 1; fi
.radiomics_env/bin/python summarize_v8.py
