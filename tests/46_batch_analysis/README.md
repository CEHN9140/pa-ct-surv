# Test46：收集批次与生存监督诊断

本轮三阶段任务的入口，统一v8、721患者、251事件；不修改主流程、既有结果或划分。批次来自`data/pact_v8/eagle_top25/split_audit.csv`，不是猜测医院/扫描仪/染色标签：第一批280、第二批440、补充1。主要批次分类仅对720例开展，补充病例在全部DFS研究中保留并在配对分解中单列。

`analyze.py`不训练深度模型：批次事件/逆KM随访/12、36、60月DFS及KM、两主批次logrank；EAGLEmean、全UNImean、CT413、早晚ABMIL post256的五折训练内标准化Logistic(C1、balanced、seed123)批次识别；train-only PCA辅助图；同批/跨批/补充相关EE/EC；仅批次Ridge-Cox(alpha1)对照。UNI均值和已验证的e5/e30表示只读复用test45/test40缓存，时序预测复用test35。

PH诊断对历史PA/CT/PAMT教师风险先用各折训练风险统计量校准。各折和合并后按fold分层的风险Cox读出进行Schoenfeld rank/KM检验、BH调整，以及0–24/24–60/>60月风险时间交互。历史Val曾选Epoch，检验是探索性的，不能据EE低直接判断违反PH，更不能把批次可识别当技术伪影因果证据。test47完整训练规模的内部选轮预测完成后，再自动输出`ph_tests_strict47.csv`和时间段效应；训练折重叠与反复研究仍限制推断。

运行：`.radiomics_env/bin/python tests/46_batch_analysis/launch.py`。真实训练烟测通过后，后台先确保46完成，再启动47/48各5个外折worker；同一worker内顺序执行条件。`suite_status.json`、各目录`fold_k.log`记录运行；所有任务完成自动核对和汇总。条件性分层Cox、跨批次训练、教师/学生概率蒸馏不在本轮自动增加。

使用当前已有环境，不升级依赖。统计图像仅本地保存；不自动提交GitHub，不上传患者表、原始特征或模型。新增Python文件的启动校验值记录于`suite_config.json`。

参考：[lifelines PH检验](https://lifelines.readthedocs.io/en/latest/lifelines.statistics.html)、[PH说明](https://lifelines.readthedocs.io/en/latest/jupyter_notebooks/Proportional%20hazard%20assumption.html)。
