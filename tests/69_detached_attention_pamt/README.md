# Test69：分离注意力前向读取与反向优化路径

固定Token Concat＋Max Pool、PAMT Top4/λ0.1、风险头256→128→1。
- B：原Cross-Attention，复用Test65 k4_w0.1五折。
- D：训练起始即Uniform，复用Test68 D五折。
- E：前向保留学习式注意力，融合损失不经过注意力权重回传Q/K，新训练五折。

E沿用安装的PyTorch2.6 MHA packed Q/K/V投影、张量布局及scaled_dot_product_attention计算。
仅在送入SDPA前detach内部投影后的q/k，等价于softmax概率detach；保留同位置attention dropout、V映射和输出映射。
使用同一SDPA前向避免手写softmax替换造成额外kernel/RNG混杂，启动前CPU/GPU均核对eval/train前向和Dropout随机状态完全一致。
病理直达、CT Value及交互前PAMT梯度保留；测试确认内部Q/K参数预测梯度为0，V非0。
Q/K投影不再由预测监督学习（PAMT也不直接作用于内部QK映射）；合并参数的Q/K行仍可能受Adam weight decay影响。
E的注意力仍随上游特征更新变化，不能解释成冻结整张注意力矩阵，也不是纯粹因果分解。

v8相同721例251事件、固定五折；Seed123/Adam1e-4/WD5e-4/Dropout0.25/Cox32/30epoch/patience10。
训练折Z-score；已有全CT无标签特征过滤。Outer Val首个最佳C-index选模、最终Train/Val eval重算，非Nested。
E所有模块新初始化，不加载已训练单模态/教师权重。B/D仅作为冻结结果参照。
五个GPU0 worker并行，不回退CPU；产物仅本目录，不修改主流程或毕业论文。
完成后输出三组Train/Val C、36/60月AUC及EE/EC，回放全部15个checkpoint，审计成功后按用户授权自动Push白名单小文件。
权重、患者级预测、图片和原始大日志仅保留本地，不提交其他修改。

启动：`.radiomics_env/bin/python tests/69_detached_attention_pamt/launch.py`。
启动前先运行test_models.py及其--gpu模式；状态status.json，发布状态publish_status.json。
