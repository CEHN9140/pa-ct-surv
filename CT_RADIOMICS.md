# CT Radiomics + DeepSurv

## Radiomics + EAGLE教师（四种融合）

入口 `pact_radiomics_train.py`；共用单模态的数据检查、Z-score、五折输出及保存流程。
CT为413->256/ReLU/Dropout；病理为25x1280->512/ABMIL->256。
Concat/Gated/Bilinear直接复用model/fusion.py；Weighted融合两个分支风险，Sigmoid标量初始权重0.5。
所有可训练模块重新初始化、联合训练，不加载已训练单模态权重。
统一Dropout.25、Adam lr1e-4 wd5e-4、Cox32尾部合并、30轮/早停10、seed123。
只有融合Cox参与优化；日志CT/PA Cox为诊断项，其系数均为0。融合入口不额外做L2，
Bilinear保留外积的signed-sqrt和L2。CT原始数据与单模态使用相同的预筛表和原始五折。

启动病理不做L2的四组（同时运行）：

```bash
bash train_pact_radiomics.sh
```

第一批完成后手动启动病理Patch做L2的四组（同时运行）：

```bash
PA_L2_NORMALIZE=1 bash train_pact_radiomics.sh
```

无自动接续任务、无额外launcher日志；各实验分别保存到logs/results/checkpoints下的
`pact_v7/pact_radiomics/`。日志和结果目录有`pal20`或`pal21`区分。
每折checkpoint包含模型参数、输入列顺序、Z-score和模型构造参数；KM/AUC/HR保存在对应结果fold中。

数据预处理与训练已分开。无需每个实验重新提取或筛选，也不再使用Ridge-Cox。

## 一次性预处理

脚本：`/home/gly001/cqj/data/lung_cancer/process_ct_radiomics.py`。
处理全部原始 `ct/image/*.nii.gz`（当前860例）及对应 `ct/mask/*.nii.gz`，不读取DFS标签或Fold文件。
输出：`/home/gly001/cqj/data/lung_cancer/ct/radiomics/`。

- `features_raw.csv`：每例ct_id＋1130维原始Radiomics特征。
- `features_filtered.csv`：统一筛选后特征，所有下游实验共用同一组列。
- `feature_selection.csv`、`selected_features.json`：删除原因及保留列。
- `extraction_qc.csv`、`failed_cases.json`：空间/强度/Mask审计及明确排除的病例。
- `cases.csv`、`extraction_manifest.json`、`filtering_manifest.json`：输入清单、配置、版本和缓存校验。
- `preprocessing.log`：逐病例进度与最终维度。

不额外截断强度，不进行图像Z-score，保留当前NIfTI值；上游HU处理来源尚不明确。
重采样为1mm³，CT用B-spline、Mask用最近邻。PyRadiomics3.0.1，binWidth25。
Original107维＋LoG（σ1/2/3mm）279维＋Wavelet（coif1，一层）744维＝1130维。
七类包括Shape、First-order、GLCM、GLRLM、GLSZM、GLDM、NGTDM；Shape仅从Original提取。
非二值、空Mask、空间不兼容或提取失败会被排除并记录，不猜测肿瘤标签，也不零填充。
训练时若既定患者缺少特征会报错，不会悄悄删病例或重新划分。

全部有效CT统一删除常量/数值近常量，再删除绝对Spearman>0.95的冗余特征。
高相关特征对中删除与当前集合平均绝对相关性更高者，同分按名称确定。
数值近常量阈值为 `16×float64 eps×max(1,最大绝对值)`。
不使用DFS标签筛选。筛选后的表保留原始特征量纲，Z-score留在每次训练内执行。
由于统一筛选包含了验证患者的特征分布，后续评价属于该预处理设置下的探索性内部验证。

后台预处理指令（同一目录只运行一个任务；现有任务完成后不要重复启动）：

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 nohup /home/gly001/cqj/pa_ct_surv/.radiomics_env/bin/python -u \
  /home/gly001/cqj/data/lung_cancer/process_ct_radiomics.py \
  --ct_root /home/gly001/cqj/data/lung_cancer/ct \
  --output_dir /home/gly001/cqj/data/lung_cancer/ct/radiomics --workers 2 \
  > /home/gly001/cqj/data/lung_cancer/ct/radiomics/preprocessing.log 2>&1 < /dev/null &
```

完整缓存会校验后直接复用；输入文件或参数变化会显式报错，请换输出目录。
源文件校验采用路径、大小和mtime，不是完整NIfTI内容哈希；特征CSV保存SHA256。

## DeepSurv训练

```bash
cd /home/gly001/cqj/pa_ct_surv
bash train_ct_radiomics.sh
```

先等预处理完成。脚本读取上述 `features_filtered.csv`，按ct_id匹配
`data/eagle/top25/all_label_roi64.csv` 的721例、251事件及已有五折。
输入维度自动读取筛选后的列数。特征表中的额外CT不会被加入训练队列。
每折重新用训练患者拟合Z-score，不重新筛选，也不在输入端做L2归一化。

模型为 `p -> Linear128 -> ReLU -> Dropout -> Linear64 -> ReLU -> Dropout -> Linear1`。
不加Sigmoid，不使用ResNet，不加载任何已训练单模态权重。
当前CT基线配置：Dropout.25、Adam lr1e-4、weight_decay5e-4、batch32、最多30轮、早停10轮、seed123。
`train_ct_radiomics.sh`和Radiomics学生均指定CPU，匹配学习率诊断的运行条件。
Seed仅在Python里设置。Cox使用Breslow处理并列事件，按事件数平均。
训练实际按患者Batch计算Cox，尾部并入上一批，不丢样本；验证在eval模式按完整验证风险集评价。
逐轮Train指标是在线训练诊断；最终Train/Val均在最佳权重的eval模式重新计算。
不做Nested CV，验证C-index用于选轮，结果是内部CV而非独立外部测试。

官方借鉴：[DeepSurv源码](https://github.com/jaredleekatzman/DeepSurv/blob/master/deepsurv/deep_surv.py)。
保留可配置MLP思路、Glorot/Xavier权重初始化、隐藏层Dropout、线性风险输出及事件平均Cox。
原版是Theano/Lasagne，每轮完整训练集一次更新，默认Nesterov，按验证Loss保存权重，损失假设无并列时间。
本项目采用PyTorch及现有CT训练循环：Adam、Mini-batch、Breslow、验证C-index选轮，未声称逐项复现原版。
原版隐藏维度不是固定128/64，这两层是本项目的轻量配置；BatchNorm未启用。

## 训练输出

- `results/pact_v7/ct_radiomics/<配置>/metrics.csv`：五折及mean/std；Train/Val C-index、Loss、Gap、36/60月IPCW AUC、HR等。
- `fold_*/`：最终Train/Val预测和KM；KM阈值来自训练风险中位数。
- `checkpoints/pact_v7/ct_radiomics/<配置>/fold_*/`：best_model.pth、preprocessor.joblib、feature_names.json、model_config.yaml。
- `logs/pact_v7/ct_radiomics/<配置>.log`：逐轮四项指标和每折生存分析；已有日志/结果不覆盖。
- `run_config.yaml`和`completed.json`：实际参数、版本、特征表哈希及完成状态。
- OOF预测只作逐折记录，不直接将不同模型的未经校准风险拼接计算总体C-index。

重载时按feature_names.json对齐列，再用preprocessor.joblib转换，然后输入由model_config.yaml重建的DeepSurv，
载入best_model.pth并调用eval()。验证AUC无法估计时保留NaN，不补造数值。

本机 `.radiomics_env` 已隔离固定NumPy1.26.4并继承UNI依赖，原UNI未修改；不依赖tests运行环境。
测试命令：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MPLCONFIGDIR=/tmp/pact_matplotlib OPENBLAS_NUM_THREADS=2 \
.radiomics_env/bin/python -m pytest tests/test_ct_radiomics.py -q
```

## Grouped Radiomics Cross-Attention

`bash train_pact_radiomics_crossattn.sh` launches four independent five-fold runs:
`class` (7 feature classes) and `source` (13 sources with Shape separated), each
with pathology patch L2 off/on. Existing runs are never overwritten.
All 413 ordered feature columns occur exactly once; grouping does not refilter,
repeat or discard features. Train-only Z-score precedes grouping. Each group has
an independent Linear/ReLU/Dropout projection to 256. The 25 pathology patch
queries use the existing ABMIL pre-pooling 512-dimensional features followed by
Linear/ReLU/Dropout to 256. Standard single-head scaled dot-product attention uses
Radiomics group tokens as keys/values, with attention dropout 0.25 and no QK L2.
Learned attention pooling aggregates the 25 outputs, which are concatenated with
the independent ABMIL 256-dimensional patient representation using ConcatFusion.
This is category/source interaction, not spatial image alignment. Only fused Cox
is optimized; branch risks are diagnostics with zero loss coefficients.

Settings match the previous four fusion runs: Cox32 with merged tail, Adam1e-4,
WD5e-4, Dropout0.25, 30 epochs, patience10, seed123, same saved five folds.
All trainable modules are newly initialized; no downstream unimodal checkpoints.
Per-fold model_config.yaml contains ordered group indices, paired with
feature_names.json and preprocessor.joblib for exact reconstruction. The existing
whole-cohort unsupervised feature prefilter and validation checkpoint selection
remain exploratory internal evaluation, not nested CV.
Logs/results/checkpoints use `pact_v7/pact_radiomics` and tags containing
`crossattention_class` or `crossattention_source` plus `pal20`/`pal21`.


## Learning-rate comparison and retained defaults

The LR1e-3 comparison completed for pathology, Radiomics CT, eight teachers,
and a student using the new LR1e-3 class/pal20 Cross-Attention teacher. Preserve
all these runs as controlled ablations.

Retained launcher defaults: pathology, Radiomics CT and teachers use Adam
LR1e-4; the Radiomics student uses LR1e-3 with the completed LR1e-4
Cross-Attention class/pal20 teacher. All use WD5e-4, Dropout0.25, Cox risk
sets32 with merged tail, max30 epochs, patience10, Python seed123 and the
saved data/eagle/top25 folds. The student uses Cox+5×listwise KD, temperature1.
No project-trained unimodal checkpoint initializes teacher/student modules.

The retained student result is0.7335 Val C-index; the student trained with the
LR1e-3 teacher is0.7344 and remains a separate ablation. The retained launcher
points to the existing completed0.7335 run and refuses to overwrite it.
CT-only and student LR1e-4/LR1e-3 comparisons should both be reported when
attributing gains to distillation. These are exploratory internal-CV results,
not proof that the chosen LR is universally optimal.
