# Test73：激活局部条件交互分支的匹配对照

A复用Test65最佳PAMT教师；B和C各新增五折GPU从头联合训练。
仅新增分支：p=LayerNorm16(UP Q)、c=LayerNorm16(UC H)，无仿射参数，eps1e-5。
B为WO(p+c)，C为WO(p⊙c)。UP、UC、WO均无bias，秩16，各新增12288参数。UP/UC相同Xavier初始值，WO相同Normal(0,0.001²)非零初始值。
保留原融合线性项，在其ReLU和Dropout之前加入新增项。不通过额外门控、增益或新损失强制激活分支。

不同于Test72零输出初始化，B/C的初始预测允许小幅偏离原模型；共享原模型参数及构造后的随机状态保持一致。LayerNorm引入非线性，B不再是可直接吸收入原线性层的映射。参数量相同并不等于函数表达能力相同。

固定tau1、PAMT Top4 lambda0.1、EAGLE Top25 Virchow2特征、Radiomics413维及训练折Zscore、v8五折721人251事件。
seed123，Adam lr1e-4、weight_decay5e-4、dropout0.25、Cox batch32、最多30epoch、patience10，Token Concat+Max Pool，风险头256→128→1。
教师全程从头联合训练，不加载项目单模态权重；不修改主流程和毕业论文结果。Outer Val C-index选首个最佳epoch，非Nested CV。

每个Cox optimizer step记录UP/UC/WO、原融合线性层及选定编码器的损失梯度范数和权重范数；时点为Adam更新前、Adam weight decay加入前。LoggingAdam与原Adam相同状态的数值更新经CPU/GPU检查，不添加反传或随机调用。
完成后对选定checkpoint评估完整和移除新增项的Train/Val C-index及风险变化RMS，同时记录分支响应和ReLU前通道Token argmax改变比例。推理移除带来分布变化，不等于分支因果贡献。
汇总四项主要指标、EE/EC、逐折差异、梯度和分支干预。最终GPU回放审计15模型30组预测及预处理/C-index/AUC。

运行test_models.py --gpu后运行launch.py，10个新训练worker后台并行，禁止CPU回退。训练完成自动汇总和审计；不自动上传患者预测、权重、原始特征、图像或大日志。

本轮同时修改归一化及初始化，不能拆分各自作用；Test72仅作历史参照。本轮B/C才是匹配对照。原基线经此前多组参数搜索筛选；单种子、反复使用的外层验证队列，结果仅为探索性证据。
