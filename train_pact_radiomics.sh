BASE=/home/gly001/cqj/pa_ct_surv
PA_L2_NORMALIZE=${PA_L2_NORMALIZE:-0}
DROPOUT=0.25
NUM_EPOCHS=30
PATIENCE=10
LR=1e-4
WEIGHT_DECAY=5e-4
COX_BATCH_SIZE=32

mkdir -p "${BASE}/logs/pact_v7/pact_radiomics"
for FUSION_TYPE in concat bilinear gated weighted; do
    TAG="eagle_top25_radiomics_${FUSION_TYPE}_pal2${PA_L2_NORMALIZE}_dropout${DROPOUT}_epochs${NUM_EPOCHS}_coxbs${COX_BATCH_SIZE}_lr${LR}_wd${WEIGHT_DECAY}"
    LOG="${BASE}/logs/pact_v7/pact_radiomics/${TAG}.log"
    if [ -e "${LOG}" ] || [ -e "${BASE}/results/pact_v7/pact_radiomics/${TAG}" ] || [ -e "${BASE}/checkpoints/pact_v7/pact_radiomics/${TAG}" ]; then
        echo "Experiment already exists: ${TAG}" >&2
        exit 1
    fi
done
for FUSION_TYPE in concat bilinear gated weighted; do
    TAG="eagle_top25_radiomics_${FUSION_TYPE}_pal2${PA_L2_NORMALIZE}_dropout${DROPOUT}_epochs${NUM_EPOCHS}_coxbs${COX_BATCH_SIZE}_lr${LR}_wd${WEIGHT_DECAY}"
    CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/pact_matplotlib \
    setsid nohup "${BASE}/.radiomics_env/bin/python" -u "${BASE}/pact_radiomics_train.py" \
      --fusion_type "${FUSION_TYPE}" --pa_l2_normalize "${PA_L2_NORMALIZE}" \
      --dropout "${DROPOUT}" --num_epochs "${NUM_EPOCHS}" --patience "${PATIENCE}" --lr "${LR}" \
      --weight_decay "${WEIGHT_DECAY}" --batch_size "${COX_BATCH_SIZE}" \
      --results_root "${BASE}/results/pact_v7/pact_radiomics/${TAG}" \
      --checkpoint_root "${BASE}/checkpoints/pact_v7/pact_radiomics/${TAG}" \
      > "${BASE}/logs/pact_v7/pact_radiomics/${TAG}.log" 2>&1 < /dev/null &
    echo "${FUSION_TYPE}: PID $!"
done
