# Test50：从Cox风险到患者事件时间概率KL

学生仍为413→128→64→1 DeepSurv；全部新初始化。固定教师为test47完整规模下的同结构联合训练PAMT-w10（病理Query/CT七组KV CrossAttention），不是用外层Val选轮的历史0.757模型。复用其FIT/STOP选轮checkpoint和完整Train重训checkpoint，核对患者池、preprocessor及完整Train/Val风险重放。没有加载单模态权重初始化教师或学生。

比较五组：Cox-only、raw-risk MSE权重10、原风险集Listwise KL(T8)权重10、患者概率KL权重1、权重10。对照共用同一教师、数据、随机初始化、患者顺序和内部STOP全局C-index选轮；选定轮数后新初始化完整Outer Train重训。Adam1e-4、WD5e-4、dropout0.25、Cox32合并尾组、最多30轮/patience10。

教师、学生各用自己的当前训练风险和训练结局拟合Breslow基线，S(t)=exp[−H0(t)exp(r)]。固定24/60月构造[1−S24, S24−S60, S60]，最后一项是60月仍无事件概率，不是无限期不复发标签。用稳定的log1mexp/expm1及float64计算，防止尾部概率数值消失；每行正规化。学生自身基线在每轮训练前以完整FIT/Train的eval风险刷新并detach，梯度只经过当前学生风险；最终checkpoint重算基线用于预测。这是交替基线校准/剖面梯度近似，不是假定H0不依赖学生参数。所有对照执行相同校准eval钩子并恢复随机状态。

概率KD=mean_patient KL(p_teacher||p_student)，无额外温度或T²。教师输出detach；概率预测在给定训练基线时与当前batch其他患者无关。总损失为原Cox+λKD。旧Listwise仍是同一32人batch内的风险集分布，MSE仍为教师原始风险和学生原始风险的MSE；这些控制不是复制历史不同教师/选轮设置的结果。

训练教师目标是其对应FIT/Train的in-sample预测，不是严格OOF。内层STOP也参与了现有教师的Epoch选择，属于同一内层数据上耦合的流水线选参，不能当独立二次验证；最终Outer Val不参与任何选轮。概率bins仍完全由标量Cox风险决定，不增加新教师信息；收益若出现，也可能来自校准和风险区域加权，不能直接认定额外病理知识被恢复。

评价复用test48的Train-only Breslow、IPCW和概率检查：C-index/EE/EC、36/60月AUC、Brier、IBS6–60、Uno及60月内动态一致性、局部校准图表。最终排序使用−RMST60（在同一Cox基线下与r同序）；并记录各损失。MSE/Listwise/概率KL量纲不同，不能直接以原始loss大小判断优劣。完整fold内Listwise eval loss也不同于训练mini-batch值，已单列。

单折：`.radiomics_env/bin/python tests/50_cox_probability_kd/run.py --fold 0`；联合后台入口在test49。五个学生×五折×选轮/重训=50次小MLP拟合，教师不重新训练。所有权重、患者概率和图像本地保存；不改v8，不自动Git提交。理论参考：[Cox/Breslow生存函数](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.linear_model.CoxnetSurvivalAnalysis.html)。
