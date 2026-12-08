# Test71：Cross-Attention温度训练对照

A：τ=1，复用Test65 k4_w0.1五折。B：τ=1/16；C：τ=1/64，各新增五折GPU从头训练，共10次。
三组注意力分别为softmax(QKᵀ/16)、softmax(QKᵀ)、softmax(4QKᵀ)。仅改变内部SDPA scale，保留Q/K/V梯度、Value与输出投影、注意力Dropout。
PAMT仍按内部MHA投影之前的原始特征点积计算，Top4、λ0.1，不改其温度或归一化定义。

固定v8原五折721人251事件；EAGLE Top25 Virchow2原始特征、Radiomics413维按训练折Zscore；Token Concat+Max Pool，风险头256→128→1。
seed123，Adam lr1e-4、weight_decay5e-4、dropout0.25、Cox batch32、最多30epoch、patience10；Outer Val C-index选首个最佳epoch，非Nested CV。
教师两分支从头联合训练，不加载项目单模态权重。B/C同原模型初始权重与CPU RNG，不影响PAMT计算。预检核验τ1 CPU/GPU前向及Dropout RNG与原实现严格相等，其他温度匹配显式公式、所有QKV预测梯度存在、PAMT值不随温度改变。

启动：`.radiomics_env/bin/python tests/71_attention_temperature/test_models.py --gpu`，随后运行`launch.py`。10个GPU后台worker并行。禁止CPU回退。
完成后自动汇总Train/Val C-index、36/60月AUC、EE/EC，以及选中checkpoint的Train/Val注意力熵、Query间相似度、H差异与logits幅度，随后GPU回放核验15模型30组预测、C-index及AUC。
不增加乘性交互、不更改主流程或毕业论文，不自动上传checkpoint、患者预测或图像。

注意：τ依据Test70最终checkpoint尺度设计，不代表新训练时的初始或最终幅度。Query差异存在不等于有效预后信息充分；本实验检验尺度变化的效果，不能预设更尖锐注意力一定更好。单种子、既有验证折反复探索及基线参数筛选带来选择偏倚。
