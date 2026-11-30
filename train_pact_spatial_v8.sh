#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.radiomics_env/bin/python -u train_v8.py --task pact --pa_model abmil &
a=$!
.radiomics_env/bin/python -u train_v8.py --task pact --pa_model gabmil &
b=$!
failed=0
wait "$a" || failed=1
wait "$b" || failed=1
if [ "$failed" -ne 0 ]; then exit 1; fi
.radiomics_env/bin/python summarize_v8.py
