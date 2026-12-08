# Test68：训练阶段的CT读取方式×PAMT 2×2对照

- A：原Cross-Attention，不加PAMT；复用Test64 token_concat_max五折。
- B：原Cross-Attention，PAMT Top4/权重0.1；复用Test65 k4_w0.1五折。
- C：从训练开始均匀权重，不加PAMT；新训练五折。
- D：从训练开始均匀权重，PAMT Top4/权重0.1；新训练五折。

四组均保留病理投影1280→512→256、七类CT编码器、V映射及MHA输出投影，逐Token拼接512→256、Max Pool、风险头256→128→1（隐藏LN/ReLU/Dropout）。
C/D不计算QK相似度来读取CT，而是Aij=1/7。仍对[B,25,7]权重逐元素施加原attention dropout0.25，再AV及输出投影；没有改为对Mean(V)施加Dropout。
因此eval时H的25个Token完全相同，训练时权重Dropout可使其不同。不同读取计算会消耗不同随机数，不宣称与cross有逐步一致的Dropout轨迹。
C/D内部QK映射不参与预测；保留原合并in_proj参数使结构/初始化一致，PAMT仍约束MHA内部映射前的病理Query与CT Token。
所有新模型从头初始化，无项目单模态/已训练教师初始化。A/B仅作为已完成比较结果，不作为C/D初始化。

v8固定五折，721例251事件；训练折Z-score，既有413维全CT无标签过滤局限不变。
Seed123，Adam1e-4，WD5e-4，Dropout0.25，Cox32，最多30epoch/patience10；Outer Val首个最高C-index选模，非Nested。
10个GPU0 worker并行，每worker一个组/折，CUDA失败不回退CPU。损失为融合Cox＋0或0.1×PAMT，无单模态辅助损失。
保留常规逐epoch日志与最佳checkpoint，最终Train/Val均eval重算。
结束后生成四组Train/Val C、36/60月AUC、EE/EC、逐折因子差异；GPU回放全部新旧20个checkpoint，再按小文件白名单自动Push。
B由此前16组搜索选出，比较是探索性的；相近均值不能证明等效。尚未加入低秩局部交互。

执行：`.radiomics_env/bin/python tests/68_uniform_reader_pamt_factorial/launch.py`。
全部新产物在本目录，读取A/B原目录但不修改。status.json记录训练/汇总，audit_status.json记录回放，publish_status.json记录Push。
仅发布代码、匿名折级汇总、配置与审计文件，不上传权重、患者预测或图片，不提交其他修改。
