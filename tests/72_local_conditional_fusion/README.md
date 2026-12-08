# Test72：局部低秩条件交互

用户指定三组：A原最佳PAMT教师；B同参数量独立模态映射；C局部低秩乘性交互。暂不增加其他模块或参数搜索。

- A复用Test65 k4_w0.1五折已审计模型。
- B：原融合Linear512→256的结果加WO(UP Q + UC H)。
- C：原融合Linear512→256的结果加WO[(UP Q) ⊙ (UC H)]。

新增分支在ReLU和Dropout之前加入，保留原加法路径及Token Concat+Max Pool。UP/UC为256→16、WO为16→256，均无bias；B/C新增参数各12288。两组UP/UC相同Xavier初始化，WO零初始化，所以初始预测与原模型相同。首步WO有梯度，UP/UC梯度从后续更新开始产生，已进行两步梯度检查。构造新增模块不改变原共享模块初始化及之后的随机状态。

B的线性独立映射可吸收到原融合线性层，严格控制的是新增参数数量、初始化及分支位置，不是相同函数表达能力；不能据此将所有差异无条件归于生物学交互。

固定tau=1、PAMT Top4权重0.1；原v8五折721人251事件，EAGLE Top25 Virchow2原始特征、CT Radiomics413维、训练折Zscore。
seed123、Adam lr1e-4、WD5e-4、dropout0.25、Cox batch32、最多30epoch、patience10，风险头256→128→1。教师两分支从头联合训练，不加载项目单模态权重。Outer Val C-index选首个最佳epoch，非Nested CV，单种子探索性分析。

启动前运行test_models.py --gpu，检查初始CPU/GPU前向及Dropout随机状态与原模型完全一致、B/C参数量及初始值相同、公式一致及梯度传播。随后launch.py并行后台GPU训练10次新模型，禁止CPU回退。
完成后自动汇总Train/Val C-index、AUC36/60、EE/EC、B−A/C−A/C−B逐折差异；记录新增项幅度及同一模型移除新增项时ReLU前各通道Token argmax改变比例。该统计并非病理重要性或因果归因，ReLU全负后并列情况不能混同。
最后对全部15模型30组Train/Val预测进行GPU回放、预处理和指标核验。原始权重和患者预测留本地，不干扰毕业论文及主流程。
