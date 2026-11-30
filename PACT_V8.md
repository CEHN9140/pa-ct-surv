# pact_v8

使用独立保存的新平衡五折。721例患者、251个DFS事件，seed123，按事件状态、各状态内观察时间四分位和收集批次分层。数据入口为 data/pact_v8/eagle_top25/all_label_roi64.csv，继续引用原有影像与特征文件。

普通五折训练，每次四折训练、一折验证，每轮按该验证折C-index保存最佳checkpoint。最多30轮，patience10，Adam，lr1e-4，weight decay5e-4，dropout0.25，Cox风险集32人。MedicalNet骨干lr1e-5。

| 类别 | 输入与模型 | 执行设备 | Val C-index |
|---|---|---|---:|
| pathology | Raw EAGLE Top25 Virchow2 CLS，ABMIL | CPU | 0.7431 |
| ct | ROI64，公开预训练MedicalNet ResNet18，无L2 | GPU | 0.7088 |
| ct_radiomics | 413维Radiomics，DeepSurv | CPU | 0.7184 |
| pact_radiomics | 病理Query／七类Radiomics KV，Cross-Attention，融合Cox | CPU | 0.7547 |

结果、checkpoint和日志分别放在 results/pact_v8/<类别>/<run名>/、checkpoints/pact_v8/<类别>/<run名>/、logs/pact_v8/<类别>/<run名>.log。四组导入自已完成的测试29/30普通五折训练，数值与checkpoint经过核对；导入未重新训练模型。

每组 source_run_config.yaml 保存原始运行配置，run_config.yaml 指向v8数据及输出位置；import_provenance.json 记录导入来源和源文件哈希。experiment_completed.json 保留原始完成记录及当时来源哈希。总表为 results/pact_v8/summary.csv。

## 重跑入口

查看有效参数与路径：

    .radiomics_env/bin/python train_v8.py --task pathology --dry_run

新实验使用独立run名，例如：

    .radiomics_env/bin/python -u train_v8.py --task pact_radiomics --run_name repeat_seed123

可选任务为 pathology、ct、ct_radiomics、pact_radiomics。入口自动保存训练日志，并拒绝覆盖已有运行。模型按实际设置从公开预训练或新初始化训练；教师两分支共同训练，项目单模态checkpoint仅作对照。

## 评估口径

该版本采用验证折选checkpoint，属于探索性内部验证。Radiomics继续使用此前全队列无监督过滤后的413列，标准化在训练折拟合。v8的CPU/GPU和数据加载设置已记录，历史v7的执行环境可能不同。新旧划分同名fold含不同患者，比较均值与增量时需保留该限制。

## 全量TRIDENT UNI病理对照

新数据入口 data/pact_v8/trident_uni/all_label_roi64.csv 使用相同v8患者划分，引用已有1024维TRIDENT UNI全量Patch，不做L2归一化或Patch筛选。使用GPU执行ABMIL普通五折，其他训练参数与v8病理一致。结果为pathology类别下trident_uni_raw_full开头的独立运行。

    .radiomics_env/bin/python -u train_v8.py --task pathology --pathology_features trident_uni

该全量输入与EAGLE Top25同时存在编码器、Patch选择及执行设备差异，比较描述完整流程性能。

### UNI逐Patch L2对照

每个1024维Patch向量进入ABMIL前做单位L2归一化，保留全部Patch。新划分、普通五折、训练参数和Raw版本一致。输出独立l2运行。

    .radiomics_env/bin/python -u train_v8.py --task pathology --pathology_features trident_uni --l2_normalize

## Raw UNI训练期Patch采样

两组普通五折对照沿用新划分、全量Raw UNI+ABMIL模型、seed123和已有v8病理超参数。训练每患者每轮无放回采样128个Patch。random在全袋中均匀随机，cluster在每WSI独立8类中按容量平衡配额再随机。不足128时使用全部。验证和最终Train评价均使用全量Patch，模型输入不做L2。

聚类标签复用历史每WSI MiniBatchKMeans8缓存，已复制到 data/pact_v8/trident_uni/cluster8。聚类计算使用UNI的L2副本，模型仍读取原始UNI。缓存按源路径、文件SHA、Patch数量和标签SHA核验；不依赖DFS或跨患者拟合。

    .radiomics_env/bin/python -u train_v8.py --task pathology --pathology_features trident_uni --patch_sampling random --patch_count 128
    .radiomics_env/bin/python -u train_v8.py --task pathology --pathology_features trident_uni --patch_sampling cluster --patch_count 128

并行运行两组可使用 bash train_path_sampling_v8.sh。输出分别为pathology下trident_uni_raw_random128和trident_uni_raw_cluster128开头的独立运行。两组完成后自动刷新v8汇总；也可单独运行 summarize_v8.py。

### Gated ABMIL matched pathology comparisons

`train_v8.py --task pathology --pa_model gabmil` reuses the existing
`model/gabmil_cox.py` tanh × sigmoid attention scorer. Projection 512,
attention hidden 128, post-pooling 256 and Cox risk head remain matched to
ordinary ABMIL. All models initialize from scratch on the same v8 five folds;
30 epochs, patience 10, seed 123, Adam lr 1e-4, weight decay 5e-4,
dropout .25 and Cox batch 32 are unchanged. Outer validation selects the best
epoch, as in the current ordinary-CV v8 controls (not nested CV).

Launch `bash train_path_gated_v8.sh` to run five separate comparisons:
EAGLE Top25 Raw, full UNI Raw, full UNI L2, Random-128 UNI Raw, and
Cluster-128 UNI Raw. Sampling configurations and full-WSI validation/final
Train evaluation match the ordinary ABMIL runs; cluster geometry uses the
existing L2 copy but the network input is raw. EAGLE remains CPU and UNI uses
GPU to match their respective existing controls. Output names contain
`_gabmil_`, preserving all `_abmil_` outputs. Each run has its own log,
checkpoint and results folder under `pact_v8/pathology`. The launcher waits
for all five runs before refreshing the completed-five-fold results index.

### EAGLE Gated pathology / Radiomics cross-attention teacher

Command: `.radiomics_env/bin/python -u train_v8.py --task pact_radiomics --pa_model gabmil`.
Uses EAGLE Top25 raw 1280-dimensional patches, GABMIL pooling, and the same
413 Radiomics features as the v8 CT baseline. Seven feature-class groups
have independent projections to 256-dimensional CT tokens. Pathology
patch projection 512-to-256 supplies 25 queries; CT tokens supply keys and
values. Cross-attention outputs are attention-pooled and fused with the
GABMIL patient representation for the final Cox risk. Gated controls the
pathology MIL attention, not the cross-attention itself.

All trainable modules initialize anew and both branches train jointly from
fused Cox loss. No trained unimodal checkpoint is loaded. The CT token
encoders replace the standalone DeepSurv risk network for fusion; selection
of Radiomics input does not imply reusing its fitted weights. Same v8 cohort,
five folds, seed123, 30 epochs/patience10, Adam1e-4/WD5e-4, dropout.25,
Cox batch32 and outer-validation checkpoint selection as the existing
ordinary-ABMIL teacher. CPU execution matches that teacher. Outputs under
`pact_v8/pact_radiomics/eagle_top25_gabmil_radiomics_crossattention_class_pal20_*`
are separate from the old teacher. `model_config.yaml` records `pa_model`
for reconstruction; its default remains `abmil` for historical checkpoints.

### MedicalNet spatial-token Cross-Attention teachers

`bash train_pact_spatial_v8.sh` launches two joint teachers with pathology
`abmil` and `gabmil` respectively. Both use the same raw EAGLE Top25 features
and saved v8 folds. CT input is the existing64³ ROI, public-pretrained
MedicalNet ResNet18 with fixed BN statistics, layer4 flattened from
[B,512,8,8,8] into 512 spatial tokens. Pathology25 projected queries and CT
projected keys/values have dimension256; cross outputs are attention-pooled
and fused with the pathology patient representation. No input/fusion L2,
no positional encoding, no alignment loss and no auxiliary branch Cox.
All downstream modules initialize anew; no trained unimodal checkpoints.
Original `pact_train.train_pact`/optimizer/evaluation are reused: lr1e-4,
CT-backbone lr1e-5, weight decay5e-4, dropout.25, Cox batch32, seed123,
30 epochs/patience10, validation best-epoch selection. Results are in
`results/pact_v8/pact/` with separate architecture tags; logs/checkpoints
follow the same tree. Two real64³ GPU forward/Cox-backward smoke checks
verified PA, CT and fusion gradients before launch.

### Radiomics teacher PAMT alignment control

`.radiomics_env/bin/python -u train_v8.py --task pact_radiomics --alignment_weight 1`
starts the ordinary ABMIL + Radiomics class-token teacher with an added
PAMT-style Top2 loss. Let Q be25 projected256-dimensional pathology tokens
and K the7 projected CT group tokens before MHA. Scores are QK^T, with no
normalization, temperature1, and no sqrt(d) scaling in this auxiliary loss.
Each query assigns an unnormalized multi-hot target to its own top2 groups;
loss is minus the sum of their log-softmax probabilities, averaged over
queries and patients. Thus target mass is2, preserving the historical loss
scale. Group matches are model-derived pseudo-targets, not spatial or
biological correspondences. No cross-patient negatives are introduced.

Training minimizes fused Cox + 1*alignment; branch Cox coefficients stay0.
The identical Cox batch32/tail merge, saved v8 folds, initialization policy,
optimizer and validation-C-index checkpoint selection are retained. Validation
and final `Val Loss` remain fused Cox; alignment and total loss are logged
separately. Weight0 preserves the prior model/output interface and training
objective. New output tags end `_pamtalignk2_w1`. This is a single exploratory
control, not evidence that similarity alignment improves complementarity.

### Radiomics students from PAMT alignment weight-10 teacher

`train_radiomics_students_v8.py` launches 8 concurrent CUDA runs: risk-set listwise KL KD (temperature1) and raw log-risk MSE, each with weights0.3/1/5/10. Student objective is Cox + weight*distillation. Inputs are the same413 Radiomics features, fold-training-only scaling; DeepSurv413→128→64→1 initialized anew. Teacher targets are the matching fold's frozen fused training risks, keyed by patient ID; the teacher was trained on these patients (targets are not OOF). No project-trained unimodal checkpoint is loaded. Teacher Top2 alignment weight10 does not carry over as student alignment.

Uses saved v8 five folds, seed123, Adam1e-4/WD5e-4/dropout0.25, batch32 merged tail, max30epochs/patience10, validation C-index selects epoch. Results/checkpoints/logs are under their respective `pact_v8/ct_student_radiomics` directories. `pamtw10_sweep_status.json` tracks each process; the sweep summary is written only after all eight complete. These are exploratory comparisons with validation selection across epochs and weights.

Temperature follow-up: `train_radiomics_students_v8.py --temperature_sweep` runs KL-only students at fixed KD weight10 and temperatures0.5/2/4/8, retaining T² scaling. Existing T1/weight10 is the reference. The four runs have `_t{T}` suffixes and separate `pamtw10_temperature_sweep_status.json` / summary outputs. All other v8 student settings remain matched. The CLI `ct_radiomics_train.py --kd_temperature` defaults to1 and only accepts nondefault temperatures for listwise-KD students.
