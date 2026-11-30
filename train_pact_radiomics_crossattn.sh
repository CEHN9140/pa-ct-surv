BASE=/home/gly001/cqj/pa_ct_surv
DROPOUT=0.25
NUM_EPOCHS=30
PATIENCE=10
LR=1e-4
WEIGHT_DECAY=5e-4
COX_BATCH_SIZE=32

mkdir -p "${BASE}/logs/pact_v7/pact_radiomics"
for GROUPING in class source; do
    for PA_L2_NORMALIZE in 0 1; do
        TAG="eagle_top25_radiomics_crossattention_${GROUPING}_pal2${PA_L2_NORMALIZE}_dropout${DROPOUT}_epochs${NUM_EPOCHS}_coxbs${COX_BATCH_SIZE}_lr${LR}_wd${WEIGHT_DECAY}"
        if [ -e "${BASE}/logs/pact_v7/pact_radiomics/${TAG}.log" ] || [ -e "${BASE}/results/pact_v7/pact_radiomics/${TAG}" ] || [ -e "${BASE}/checkpoints/pact_v7/pact_radiomics/${TAG}" ]; then
            echo "Experiment already exists: ${TAG}" >&2
            exit 1
        fi
    done
done
for GROUPING in class source; do
    for PA_L2_NORMALIZE in 0 1; do
        TAG="eagle_top25_radiomics_crossattention_${GROUPING}_pal2${PA_L2_NORMALIZE}_dropout${DROPOUT}_epochs${NUM_EPOCHS}_coxbs${COX_BATCH_SIZE}_lr${LR}_wd${WEIGHT_DECAY}"
        CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/pact_matplotlib \
        setsid nohup "${BASE}/.radiomics_env/bin/python" -u "${BASE}/pact_radiomics_train.py" \
          --device cuda --fusion_type crossattention --radiomics_grouping "${GROUPING}" --pa_l2_normalize "${PA_L2_NORMALIZE}" \
          --dropout "${DROPOUT}" --num_epochs "${NUM_EPOCHS}" --patience "${PATIENCE}" --lr "${LR}" \
          --weight_decay "${WEIGHT_DECAY}" --batch_size "${COX_BATCH_SIZE}" \
          --results_root "${BASE}/results/pact_v7/pact_radiomics/${TAG}" \
          --checkpoint_root "${BASE}/checkpoints/pact_v7/pact_radiomics/${TAG}" \
          > "${BASE}/logs/pact_v7/pact_radiomics/${TAG}.log" 2>&1 < /dev/null &
        echo "${GROUPING}, PA L2=${PA_L2_NORMALIZE}: PID $!"
    done
done
