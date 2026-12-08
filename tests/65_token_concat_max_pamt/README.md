# Test65：Token Concat＋Max Pool的PAMT参数实验

固定Test64的token_concat_max结构：病理Q与交互H逐Token拼接512→256，沿25个Token取Max，风险头256→128→1（隐藏LN/ReLU/Dropout）。
仅增加PAMT：内部MHA投影前Q和CT Token点积相似度、沿7类CT Token做log-softmax，对TopK负log概率求和，再平均患者/Query。
TopK不截断Cross-Attention前向，全部7类CT Token继续参与。
配置：TopK=1、2、4、7 × lambda=0.1、1、5、10，共16组80次新训练。TopK求和不除以K，与毕业论文约定一致，因此K也改变损失尺度。
无PAMT对照复用Test64同结构已审计的5折。非完整穷举，不承诺全局最优。

v8五折、721例251事件、413维Radiomics/EAGLE25 Raw Virchow2固定特征不变。训练折Z-score。
Adam1e-4、WD5e-4、Dropout0.25、Seed123、Cox32、最多30epoch、patience10。
融合Cox＋lambda×PAMT，无单模态辅助损失。每折新初始化，不加载任何项目已训练单模态/教师权重。
Outer Val C-index取首次最佳，不是Nested CV；Train最终指标eval重算。既有全CT队列无标签过滤局限保留。
16个GPU0 worker同时后台训练，各自顺序五折；不允许CPU回退。只读取Test64代码，不修改Test64、主流程或毕业论文。

启动：`.radiomics_env/bin/python tests/65_token_concat_max_pamt/launch.py`。
状态status.json；逐epoch日志results/<arm>/fold_<k>/training.log；全部完成自动输出report.md、fold_metrics.csv、summary.csv。
所有新产物保存在本实验目录，不自动Push。
提交前可运行`audit.py`，在GPU回放80个选中checkpoint，核对160组Train/Val预测、C-index与36/60月AUC、训练折标准化及源码哈希；聚合审计证据保存在audit.json。无PAMT对照的5折已在Test64单独审计。
