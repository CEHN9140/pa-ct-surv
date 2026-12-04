# GPU PAMT权重与KL温度：独立参数对照

不修改毕业论文结果、主流程或test52/53。使用本轮论文GPU训练器、同一v8五折721患者251事件、EAGLE Top25 raw Virchow2 CLS1280与Radiomics413。明确要求CUDA，禁止CPU回退。

两条独立轴：

- 教师PAMT权重0/0.1/1/5/10/20，固定点积、温度1、Top2、普通ABMIL、七类CT KV单头Cross-Attention。权重10直接引用本轮已完成GPU教师，不重复训练，其余全部从头联合训练，不加载单模态权重。
- 学生Listwise KL温度0.5/1/2/4/8/16，固定KD权重10和本轮PAMT10 GPU教师，保留原风险集KL的T²补偿。温度8直接引用本轮已完成GPU学生，其余新初始化。教师目标为同折训练集风险（in-sample，不是OOF）。这组温度比较并不同时更换教师。

其余固定Adam lr1e-4、WD5e-4、Dropout.25、seed123、30epoch、patience10、Cox32尾部合并。直接调用`ct_radiomics_train.main`，保持原训练/验证批次及C-index实现。按Outer Val C-index选轮，非Nested，反复使用既定队列的探索性参数比较，不把最大均值当作已证实泛化优势。

共10个新配置、50次五折训练。`launch.py`后台同时运行3个配置，避免干扰尚在运行的论文比较。日志`logs/`、权重`checkpoints/`、预测`results/`，全部在本实验内。基准不复制大文件，`references.json`保留其路径和结果哈希。完成后自动复算所有患者预测的C-index并输出逐折、均值标准差、相对本轮基准差值与36/60月AUC。仅全部成功才写`verification.json`。

实施：核对当前GPU基准与原CLI参数 → 测试参数构造和目标依赖 → 从原入口后台运行 → 完成后统一核验汇总。不自动覆盖论文或push。
