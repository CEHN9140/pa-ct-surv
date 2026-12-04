# Test59：互补性与可学习交互的匹配检验

仅新增独立测试，不修改主流程、毕业论文、患者标签、特征或划分。不训练学生，不加载项目单模态checkpoint初始化教师。所有训练在GPU，从新初始化联合训练两分支。

## 固定问题与对照

1. 复用Test58的C（无PAMT）/D（Top2，λ=10）多模态教师，对Train和Val分别运行完整Query、患者内平均Query、仅Outer Train计算的固定平均Query、均匀CT读出。只改变跨模态Q/读出，患者自身K/V与独立病理分支不变。冻结的仅是已经训练好的多模态教师，目的是推理诊断。
2. 新增两个五折联合训练模型：
   - additive：`r=r_PA+r_CT`。
   - interaction：`r=r_PA+r_CT+sum((A z_PA)*(B z_CT))`，固定秩R=4，不搜索超参数。

PA为EAGLE Top25、Raw Virchow2 CLS1280→ABMIL（512/128/256）；CT为全部413维→原DeepSurv（128/64/1）。交互使用PA的256维与CT的64维患者表示，两个无bias线性投影到4维，逐维相乘求和。两因子均以N(0,0.01²)小非零权重初始化，允许首步两个因子都有梯度；交互初始函数与加性组不严格相同。其余分支参数逐元素相同，所有分支同时训练。两组均实例化同样因子以保持初始化/RNG一致，additive组因子不参与损失。

采用同一融合Cox Loss，无额外单模态Cox、PAMT、对齐、蒸馏或交互正则。原v8五折721例/251事件；seed123、Adam1e-4、WD5e-4、dropout0.25、Cox32尾部合并、最多30epoch、patience10。沿用Test58的Outer Val C-index选轮（非Nested），两组各自按同一规则选轮。训练日志中的在线Train C仅供过程观察，最终Train与Val统一在选中checkpoint的eval模式重算。

这与将既有单模态风险平均不同：本轮两个分支由相加风险共同监督，均从头训练。乘性交互不保证为独立于主效应的统计学纯交互（潜在表示会更新，也可编码常量），不能因其无收益证明不存在交互。

## 输出与核验

五个fold进程各自先训练两个新模型，再做C/D冻结诊断。保存原始预测及分解`r_PA/r_CT/r_I`，核验融合和组成之和。另在interaction模型同一权重下令r_I=0，仅作为冻结干预，不能替代独立训练的加性对照。

汇总Train/Val C-index、EE/EC、36/60月IPCW AUC、风险Spearman、纠正/破坏与配对翻转。验证集固定模型的配对区间按fold内患者重采样；不把患者对当独立样本。训练集患者跨fold重复，Train结果只作描述，不当独立重复证据。

Q替换会改变模长/分布，均匀读出也有推理分布变化；观察到不敏感只能定位当前模型的依赖，不能区分所有可能架构的表达能力与原始信息。所有结果是单seed、反复探索队列上的内部分析；Outer Val选轮和多重比较限制结论。

运行：`.radiomics_env/bin/python tests/59_teacher_interaction_value/launch.py`。完成后自动汇总；人工核验后只推送代码、配置、无患者标识的聚合结果。权重、患者级预测、日志和图片保留本地。

完成后的简要解读：[findings.md](findings.md)；完整数值：[report.md](report.md)。核验可用`.radiomics_env/bin/python tests/59_teacher_interaction_value/finish.py`从本地预测重新生成汇总（不重新训练）。
