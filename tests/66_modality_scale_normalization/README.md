# Test66：融合前分模态尺度归一化

固定Test64 Token Concat+Max Pool教师，v8五折、721例251事件、原病理Top25与413维Radiomics。四组均从头训练五折，共20次新GPU训练。
Q为原病理投影[25,256]，C为七类CT Token[7,256]，H为交互输出[25,256]。
- A：不额外归一化。
- B：Cross-Attention输入LN(Q)/LN(C)，包括CT的K和V输入；Concat的直接病理路径仍使用原Q。
- C：Cross-Attention不变，Concat前分别LN(Q)/LN(H)。
- D：两处均做。

全部LN沿最后256维、eps1e-5、无仿射参数，不是L2归一化。无额外训练参数、不改变初始化或RNG。
后续均为逐Token拼接512→256/ReLU/Dropout、Max Pool、256→128→1风险头（隐藏LN/ReLU/Dropout）。
只训练融合Cox，PAMT及单模态辅助权重均为0。所有模块新初始化，不用项目已训练单模态/教师权重。
Seed123、Adam1e-4、WD5e-4、Dropout0.25、Cox32、最多30epoch、patience10。Outer Val首个最高C-index选模，不是Nested。
Z-score训练折拟合；既有全CT队列无标签预过滤局限保留。主流程和毕业论文不修改。

每epoch在既有Val前向中记录分模态原始/实际输入token范数、融合W_P Q与W_C H的响应范数及其比值，无额外随机采样。
最佳checkpoint下对完整Train/Val再测尺度；逐通道响应来自实际融合线性权重块、不含共用bias。
记录4种冻结干预：标准化CT输入置0、病理输入置0、Concat直接病理路径置0、Concat交互CT路径置0。
前两者保留网络bias，后两者在可选Concat LN后置0；均有分布变化，不能据此做强因果解释。
独立训练对照仅复用毕业论文单模态指标，不作为初始化；其结构容量与本实验不完全匹配。
原始患者级预测只保存在本地private目录；汇总仅输出无患者标识的折级/epoch级统计。

四个worker GPU0并行，每worker顺序五折，禁止CPU回退。结束后自动汇总、GPU回放20个checkpoint及40组预测，A须精确复现Test64基线指标。
用户已授权完成后Push：audit通过才按publish.py固定小文件白名单提交并Push，拒绝混入已有暂存文件，不上传权重、图片、患者预测或主流程修改。
若GitHub失败，publish_status.json保留失败原因及已产生commit，不虚报Push成功。

启动：`.radiomics_env/bin/python tests/66_modality_scale_normalization/launch.py`。
查看status.json；每轮日志results/<A-D>/fold_<k>/training.log；发布状态publish_status.json。
