# Test49：批次分层Cox干预

只改训练目标，不改网络主体、原始v8五折、影像输入或主流程。721患者/251事件；EAGLE Top25 Virchow2 CLS1280普通ABMIL、CT413 DeepSurv、PAMT-w10教师各比较普通Cox和按文件收集批次分层Cox。

两臂从相同新权重出发，使用相同的128人风险批次（合并尾组）、患者顺序、Adam1e-4/WD5e-4/dropout0.25/max30/patience10。复用test47n100的FIT/STOP患者划分，**两臂都按STOP中两个主要批次的同批可比较患者对C-index选轮**；同时记录STOP全局C-index。随后重新初始化、完整Outer Train重训选定轮数，Outer Val仅最终评估。不加载项目已训练单模态权重初始化教师。

分层损失为各层Cox的事件数加权平均，即Σ_b E_b L_b / Σ_b E_b，保持总事件归一化；只在同一层构建风险集。零事件层贡献0，全部零事件返回可微0。教师仍加10×原PAMT Top2点积损失，不修改对齐结构。单例补充患者保留在独立层，因无对照无法提供有效层内排序监督，不强行合并到其他批次。

首要评价为同批次C-index、EE/EC；补充整体C-index、跨批EE/EC、AUC36/60及各批风险均值/SD。分层Cox不能识别任意的批次间风险平移，因此不把全局原始风险排序当已校准的跨批次绝对风险。此处“跨批”是既有五折中不同批次患者对，不是Leave-One-Batch-Out或外部泛化。批次只参与训练风险集和诊断，不作为额外网络输入；收集批次未经证实为医院、扫描仪或染色域。

单折运行：`.radiomics_env/bin/python tests/49_stratified_cox/run.py --fold 0`；联合后台入口：`.radiomics_env/bin/python tests/49_stratified_cox/launch.py`。每项真实fold0烟测完成后启动49/50各5个GPU外折worker；每个worker内部顺序运行模型条件。该项3模型×2目标×5折×选轮/重训=60次小输入拟合。完成后自动验证患者、标签、指标，生成results表格与报告。单种子、反复探索队列、既有全队列无标签CT过滤等限制仍保留，不根据五折均值宣布统计优越性。

所有模型、预测、校准与日志留在本测试内；不改test≤48，不自动Git提交。理论参考：[lifelines分层Cox说明](https://lifelines.readthedocs.io/en/latest/Survival%20Regression.html)。
