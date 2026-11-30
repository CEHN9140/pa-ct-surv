#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
pids=()
for weight in 0.1 5 10 20 50 100; do
    .radiomics_env/bin/python -u train_v8.py --task pact_radiomics --alignment_weight "$weight" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then echo 'Alignment sweep failed; inspect individual logs'; exit 1; fi
.radiomics_env/bin/python summarize_v8.py
