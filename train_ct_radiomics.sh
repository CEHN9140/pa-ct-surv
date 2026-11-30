BASE=/home/gly001/cqj/pa_ct_surv
PYTHON="${BASE}/.radiomics_env/bin/python"
COHORT_CSV="${BASE}/data/eagle/top25/all_label_roi64.csv"
FEATURE_FILE=/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv
DROPOUT=0.25
NUM_EPOCHS=30
PATIENCE=10
LR=1e-4
WEIGHT_DECAY=5e-4
BATCH_SIZE=32
TAG="radiomics_deepsurv_dropout${DROPOUT}_epochs${NUM_EPOCHS}_bs${BATCH_SIZE}_lr${LR}_wd${WEIGHT_DECAY}"
LOG="${BASE}/logs/pact_v7/ct_radiomics/${TAG}.log"

if [ ! -x "${PYTHON}" ]; then
    echo "Radiomics environment missing; see CT_RADIOMICS.md" >&2
    exit 1
fi
if [ -e "${LOG}" ]; then
    echo "Log already exists: ${LOG}" >&2
    exit 1
fi
mkdir -p "$(dirname "${LOG}")"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/pact_matplotlib \
setsid nohup "${PYTHON}" -u "${BASE}/ct_radiomics_train.py" \
    --cohort_csv "${COHORT_CSV}" --feature_file "${FEATURE_FILE}" --device cpu \
    --num_epochs "${NUM_EPOCHS}" --patience "${PATIENCE}" --lr "${LR}" --weight_decay "${WEIGHT_DECAY}" \
    --batch_size "${BATCH_SIZE}" --dropout "${DROPOUT}" \
    --results_root "${BASE}/results/pact_v7/ct_radiomics/${TAG}" \
    --checkpoint_root "${BASE}/checkpoints/pact_v7/ct_radiomics/${TAG}" \
    > "${LOG}" 2>&1 < /dev/null &
echo "PID: $!"
echo "Log: ${LOG}"
