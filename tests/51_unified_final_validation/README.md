# Test51：统一协议的最终多种子验证

按附件固定最终对照，不增加网络结构、损失网格或温度搜索。不改pact_v8、既有结果、特征或患者划分。721例、251事件，五折固定；内部FIT/STOP完全复用test47n100，并在三种子间固定。种子123/456/789改变新网络初始化、Dropout和患者顺序，不能解释为三个独立患者队列。

|类别|方法|
|---|---|
|病理|固定EAGLE Top25 Virchow2 CLS1280 Mean+Ridge-Cox；普通ABMIL|
|CT|413维Radiomics Ridge-Cox；原DeepSurv413→128→64→1|
|教师|独立PA/CT风险等权平均；病理Query/七组CT KV CrossAttention；同结构+PAMT Top2点积w10|
|学生|无蒸馏（直接引用同种子CT）；CT自Listwise KL；PAMT风险MSE；PAMT风险Listwise KL|

CT无蒸馏行是相同CT模型的别名，不重训、不当额外样本。CT自蒸馏仅为诊断性正则化对照，使用同种子CT基线风险输出，**不复制它的权重初始化学生**；它不是拟议的多模态教师。MSE和Listwise均固定权重10；KL温度8并保留现有风险集KL及T²定义。MSE模仿原始标量风险，未额外Z-score。教师只用同种子PAMT10，不根据外层结果选择教师或种子。没有概率KL、分层Cox或其他新结构。

全部神经模型新初始化；教师病理和CT分支联合优化，绝不从项目单模态权重warm-start。固定公共特征继续使用。参数：Adam1e-4、WD5e-4、Dropout.25、Cox32尾组并入、最多30轮、patience10。所有模型在同一内部STOP以全局C-index选Epoch，然后在完整Outer Train**重新初始化**训练所选预算。教师目标匹配FIT/full两个阶段：选择学生时使用仅FIT训练的相应源模型，最终refit使用完整Train源模型。源模型也在同一STOP选过Epoch，属于耦合内层流水线调参，不能当作独立的二次验证；Outer Val不选轮。

独立风险平均固定0.5/0.5，PA和CT分别以对应训练预测的均值/总体SD标准化，不拟合融合系数或在Val找权重。

## 避免重复训练

先核验并复用完全匹配的seed123结果：test47 PA/CT/PAMT及test50 MSE/KL的select/refit checkpoint。复用是完整已结束条件的复制及风险重放，不加载后继续训练，也不将单模态权重装进教师/新学生。seed123的CrossAttention和自蒸馏仍从头训练；456/789的七个神经条件全部从头训练。这样保留完整三种子对照，新增160次小输入神经拟合，复用50次已完成的选轮/重训。PA Ridge从test47核对读出重放，CT Ridge重新拟合相同训练内3折alpha网格1/10/100/1000/10000/100000。两个Ridge读出各自每个外折只拟合一次，在种子间共享，重复记录不构成重复统计证据。

## 输出和统计

`private/fold_k/seed_s/method/select`与`refit`保存阶段权重、预测、实际Epoch/步数及来源校验；预处理仅由对应训练池拟合。所有最终Train指标在选定完整模型的eval模式重算。记录C-index、EE/EC、36/60月IPCW AUC与全折Cox。Ridge、固定平均和神经网络比较的是完整流程，不能把差异唯一归因于某个模块。

最终results含逐折/逐种子指标、每种子五折均值与SD、跨种子的均值/SD/min/max、配对逐折差值、正向种子数。重点比较：ABMIL−PA Ridge，DeepSurv−CT Ridge，教师−独立平均，PAMT−CrossAttention，学生−CT/self-KL/MSE/Ridge。五折训练集重叠、同患者多种子重复和确定性读出均不当成独立15个样本；不凭三种子结果声称统计显著。

已有全CT队列无标签过滤413维、反复探索当前队列、教师in-sample训练风险目标与单队列限制保留。不是外部验证或信息上限证明。原始数据、患者级预测、权重及日志本地保存，本轮不自动Push。

## 运行

```bash
.radiomics_env/bin/python -m unittest discover -s tests/51_unified_final_validation -p 'test_*.py'
.radiomics_env/bin/python tests/51_unified_final_validation/run.py --fold 0 --smoke
.radiomics_env/bin/python tests/51_unified_final_validation/launch.py
```

真实烟测验证新seed456的全部条件，另核验seed123十个阶段checkpoint重放；通过后后台启动5个GPU外折worker，每个内部依次跑三个种子，避免同时启动大量相互竞争的模型。`status.json`、`fold_k.log`记录进度，完成后自动校验和汇总。
