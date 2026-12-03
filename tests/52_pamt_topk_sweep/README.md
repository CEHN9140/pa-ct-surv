# PAMT TopK：论文教师配置对照

独立实验，不修改主流程或论文归档。TopK=1,2,3,4,5,6,7；固定EAGLE Top25、7类Radiomics413、普通ABMIL、单头Cross-Attention。保留原始TopK负log概率**求和**，权重10，点积温度1。因此K同时改变目标覆盖与损失尺度；K=7鼓励均匀类别概率，是边界对照，不能当作七类都正确的对应证据。

原v8五折721例251事件；新初始化、联合训练，不加载单模态权重。Adam1e-4、WD5e-4、Dropout.25、Cox32尾部合并、seed123、30epoch、patience10。与论文一致按Outer Val C-index选轮，非Nested，属于探索性比较。GPU运行与论文CPU存在数值执行差异，所以K2重训为匹配对照。

每配置完整五折。记录原训练日志、Cox/对齐/总训练损失、最终eval Train/Val指标、36/60月AUC、患者预测、模型配置和checkpoint。所有产物仅在本目录。`launch.py`启动两个GPU工作进程，完成后汇总，不自动push。

实施计划：复用主流程训练器；实验内扩展可变Patch数量模型/数据读取；核对K2/25数值及梯度一致性；测试TopK边界；真实数据GPU短训重载；预检后后台启动。保持所有原文件不变。
