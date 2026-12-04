# 教师三参数完整有限网格，8组GPU并行

用户要求进一步穷举并提高并发。范围：EAGLE Patch数10/25/50/100；PAMT TopK1–7；权重0/0.1/1/5/10/20。168个名义组合中，权重0时TopK完全不参与训练，等价项按每个Patch数量合并，共144组有效配置。32组匹配的GPU历史结果复用，112组新训练，每组五折，共560次新拟合。

同原v8五折721例251事件、EAGLE/CHIEF固定评分+Virchow2 CLS1280 raw、Radiomics413训练折Z-score、普通ABMIL和单头病理Q/七类CT KV Cross-Attention；所有新模块从头联合训练，无项目单模态权重初始化。Adam lr1e-4、WD5e-4、Dropout.25、seed123、30epoch、patience10、Cox32合并尾部，保留原PAMT求和定义和温度1。Top100有1例候选不足100，保留其全部候选，不删除患者。

复用test55已通过GPU短训和重载核验的训练代码，运行时将新输出根目录隔离至本目录。32组参考仅只读，不复制权重、不重训。新日志/配置/权重/患者预测均在本目录。仅GPU0，拒绝CPU回退。主机112逻辑CPU、约491GiB可用内存、GPU约49GB显存，启动前无计算进程；据此将上限从4提高至8。不把GPU活动率当作理论算力使用率；并发增加不保证线性加速。

评分与test55一致：Val C-index、36/60月AUC降序、正向Train−Val差距升序的四项等权平均秩。报告保留全部原指标和Pareto标记。同分优先Val C、36月AUC、60月AUC、固定ID。结果仅是该有限网格内的探索性最优，Outer Val同时用于epoch和参数选择，不是无偏外部验证，也不保证未列入的连续权重更差。

完整新网格只扩展教师，不重复test55已结束的学生训练，也不自动替换论文结果或push。`launch.py`启动，`status.json`查看进度。完成后复算每组五折患者覆盖、标签、C-index及AUC，写`teacher_rankings.csv`、`selected_teacher.json`、`verification.json`。
