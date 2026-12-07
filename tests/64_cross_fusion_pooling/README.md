# Test64：三种融合方式×三种Token池化

使用毕业论文相同v8五折、EAGLE Top25 Raw Virchow2特征和413维Radiomics。
每位患者生成病理Query Q=[25,256]及病理引导的CT交互输出H=[25,256]。

三种融合：
- separate：Q/H分别池化为256维，拼接512维，风险头512→256→128→1。ABMIL时两侧独立打分。
- token_concat：逐位置拼接[Q,H]为[25,512]，共享Linear512→256/ReLU/Dropout融合，再池化，风险头256→128→1。
- residual：U=LN(Q+Dropout(H))；Z=LN(U+FFN(U))，再池化，风险头256→128→1。FFN为256→512→256，GELU及Dropout。

风险头每个隐藏层均使用LayerNorm、ReLU和Dropout0.25，输出层为无激活线性层。

每种各跑三种池化，均沿25个Token聚合，保留256维通道：
- mean：等权平均。
- max：逐通道取25个Token的最大值，各通道可来自不同Token。
- abmil：Linear256→128/Tanh/Dropout/Linear128→1打分，沿Token Softmax，加权求和。普通ABMIL池化，不使用gated版本或额外post-pooling MLP。

九个独立worker并行GPU0，每个worker依次从头训练五折，共45次。无CPU回退。
新初始化所有可训练模块，不加载本项目单模态权重，也不加载已训练教师。
共享上游权重和模型构建后的随机状态跨组一致；不同结构训练时消耗随机数不同，不宣称相同优化轨迹。
仅融合Cox；PAMT/单模态辅助Cox均为0。辅助输出为零占位，无独立预测意义。
Seed123，Adam LR1e-4，WD5e-4，Dropout0.25，Cox32，最多30epoch，patience10。
每轮结束后固定模型eval验证，Outer Val C-index选首次最佳，不是Nested CV。
最终Train/Val在选中模型eval模式重算。沿用全CT队列无标签过滤的413维特征，Z-score仅训练折拟合。
不同融合结构参数量不同，逐fold记录；组间性能差异不能仅归因于单一算子。

启动：`.radiomics_env/bin/python tests/64_cross_fusion_pooling/launch.py`。
状态：`status.json`；epoch日志：`results/<arm>/fold_<k>/training.log`。
全部完成后自动生成report.md、summary.csv、fold_metrics.csv，不自动Push。
提交前运行`audit.py`：GPU回放45个选中checkpoint，对照90组Train/Val预测，复算C-index与36/60月AUC，核对训练折标准化及训练源码哈希；聚合证据保存在audit.json。
全部产物保留在本目录，主流程和毕业论文归档不修改。
