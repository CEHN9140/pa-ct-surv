# Test77：Teacher Prediction Variance and Common Error Analysis

固定Test65最佳教师结构和目标：EAGLE Top25 Virchow2、CT Radiomics413维、Cross-Attention tau1、Token Concat+Max Pool、Cox+0.1PAMT Top4。
种子预先固定123/42/7，原v8五折721人251事件。训练随机性改变初始化、Dropout和训练患者顺序；数据角色不随训练种子变化。

## 30次新GPU训练

每个fold的Outer Train按事件分层拆分80% FIT/20% STOP，固定划分种子123，三个种子完全共享划分。
每个seed/fold先在FIT训练、STOP选轮，max30epoch、patience10、首个最佳STOP C-index。
随后在完整Outer Train上重新初始化同一seed，重设Adam，严格训练所选epoch数；不使用内层权重，不迭代Outer Val进行选模。
内层StandardScaler只拟合FIT，外层只拟合Outer Train；Outer Val仅训练完成后评价。
总计15次内层选轮＋15次外层从头重训。15个GPU worker后台并行，每个依次完成两阶段；严禁CPU训练回退。
原始Seed123历史模型使用Outer Val选轮，故本轮不复用该权重，以保持正式对照协议一致。

其余固定seed以外的原设置：Adam lr1e-4、WD5e-4、dropout0.25、Cox batch32及原尾批合并规则、风险头256→128→1，不修改特征、划分、损失或主流程。无项目单模态初始化。

## 固定集成与误差分析

每个模型的风险均值和总体标准差(ddof0)只由对应Outer Train eval风险计算，同一变换应用Train/Val，然后三成员等权平均。不根据Outer Val选择成员、轮数或权重。
全部患者对比较严格限制在同一fold，避免不同模型/折的风险标度或患者重复引入跨折比较。

- 三个种子的五折平均C-index均值/样本标准差，以及每折内的种子波动；与折间标准差区分。
- 同折风险Spearman、严格错误集合Jaccard、可比较对排序分歧比例，分别报告Overall/EE/EC。
- 可比较患者对中0/1/2/3个模型严格正确的比例，风险并列另列；正式C-index仍按并列0.5分。多数投票仅描述，不用于风险预测。
- 固定集成Train/Val C、EE/EC、AUC36/60，与单模型平均比较。
- 逐成员统计集成纠错、破坏及含并列的净信用变化，不将多个成员的纠错计数当作独立患者对相加。

每成员每阶段均保存本地预测、scaler及权重以供审计。最终回放30模型60组预测、10组集成预测，核对角色隔离、scaler样本数、内层最佳epoch、外层固定轮数、重新初始化及train-only集成标度。

## 预检与限制

test_protocol.py检查角色独立于训练种子、训练标度不受验证预测影响、患者对及并列规则；相同条件下本地内层训练器两epoch选中checkpoint与原train_pact逐参数一致；固定轮数重训不调用验证。
先运行test_protocol.py --gpu，再运行launch.py。status.json记录状态，各worker日志记录inner/outer进展。

此设计是固定三种子、多模态教师的训练随机性与共同观测错误诊断，不能严格识别统计偏差、方差和不可约噪声。只有三个种子，不将患者对或重复训练折当独立样本。内层使用单次STOP而非多折内层CV；原特征的全队列X-only过滤、历史结构参数选择及反复观察同一队列的限制仍保留。
不直接把历史Outer Val最佳指标与本轮内层选轮结果归因比较，不据共同错误断言输入信息不足。
原始数据、患者预测和权重留本地，不改毕业论文和主流程结果。
