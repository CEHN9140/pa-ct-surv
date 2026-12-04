# 教师CT信息路径：A/B/C/D匹配对照与冻结均匀干预

本轮按实验设计技能的阻断/匹配思路，固定病理分支、共同CT读出及融合头，以原v8五折为配对单位；不把患者对当独立样本。仅研究教师，不新训单模态或学生。

- A：完整413维→Linear256/ReLU/Dropout，再经共同Value和输出仿射读出，联合病理ABMIL融合。
- B：七类独立256维Token→共同Value仿射→MeanPool→共同输出仿射，无病理Query引导。
- C：七类Token→病理Query单头Cross-Attention→learned Pool→融合，无对齐。
- D：C+PAMT点积Top2、权重10。

所有融合头均为原`ConcatFusion(256,256,256,.25,128)`，病理为固定EAGLE Top25 raw Virchow2 CLS1280上的原ABMIL。A/B保留与C相同的V和输出投影，使B在eval时与同权重C的均匀注意力干预数值对应；A同样经过该读出，以免比较时遗漏两层仿射映射。A不是此前CT64维Concat，不能直接复用该比较。A/B新增训练共10次；C/D复用本轮严格匹配GPU结果，不加载这些权重训练A/B。四组的PA、共同MHA及融合头新初始化逐元素相同，A新增全向量编码器在fork_rng内构造，不扰动共同初始化。没有单模态checkpoint初始化。

为保持已有C/D训练协议，训练沿用原GPU `train_pact`：Adam1e-4、WD5e-4、Dropout.25、seed123、30epoch、patience10、Cox32尾部合并，逐患者训练、32患者eval；每折训练集Z-score，Outer Val C-index选轮。病理与CT参数联合更新，两条单模态辅助Cox权重均为0。A/B实例保留不参与前向的共同模块以匹配初始化，不能按实例总参数量声称有效容量完全一样。C的Query投影、Q/K参数、池化及Attention Dropout本来就是交互机制的一部分；训练对照不能完全拆开每项影响，也不能把观察到的差异全归因于病理引导。

五个GPU进程按fold并行，每个依次新训A、B，然后对已保存C/D做真实完整和均匀注意力验证推理。原始7个Value映射和输出映射保持不变，只将读出权重替换为1/7；独立病理ABMIL和融合头不变。该冻结干预不参与选模，只是输入/交互分布扰动诊断，不是新提出的冻结编码器方法。

记录融合Train/Val C-index、36/60月AUC、EE/EC、配对纠正/破坏、全量与均匀推理的Spearman；同时计算同患者不同Query的Attention余弦、有效CT类别权重、跨患者有效权重余弦及熵。不能把患者内相似直接等同于患者间相似，也不能把Attention权重当组织对应真值。逐患者核验有效7类权重聚合能够还原原池化特征。

结果全部在本目录，不改论文、主流程和其他tests。患者级预测/Attention和权重保留本地；仅完成核验后push代码、配置和无患者标识汇总。固定模型患者bootstrap仅描述条件区间，未覆盖重新训练、选轮、连续探索和多重比较。

另增加两个冻结Q-only控制：同一患者Query取均值并复制到25行，或将Outer Train所有患者的Query平均为固定向量后替换验证Q。K/V仍来自验证患者自己的CT，独立PA分支不变。固定均值不使用Outer Val或DFS标签重新拟合。平均也改变Query模长和分布，结论保留该限制，不把验证性能变化当作纯生物学因果效应。

运行入口：`.radiomics_env/bin/python tests/58_teacher_information_path/launch.py`；完成后用`audit.py`复核患者归属、Train/Val C-index与IPCW AUC。结果解读见[findings.md](findings.md)，完整汇总见[report.md](report.md)。配置中的源码哈希保留启动时快照；新增Query诊断、发布审计的当前源码哈希另见`publication_audit.json`。
