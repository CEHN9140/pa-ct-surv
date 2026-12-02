# Test47：固定验证折的患者规模学习曲线

共享工具在test46；四组为EAGLE Top25 Mean1280→Ridge-Cox、普通ABMIL、CT413 DeepSurv、PAMT-w10教师。全部使用相同v8外层验证患者；仅Outer Train变为25/50/75/100%，比例按患者取整，子集严格嵌套。按事件×固定12/36/60月时间段×已存收集批次分配配额，seed123。补充singleton不强行复制或合并。

每个子集内部通过相同配额顺序划分80% FIT/20% STOP；Scaler只拟合FIT，神经模型在STOP C-index选Epoch，再从新权重在整个子集重训选定轮数，Outer Val只最终评价。Ridge用训练内3折选择既有alpha网格；Scaler随读出FIT拟合。不加载项目训练好的单模态模型初始化教师。

Adam1e-4/WD5e-4/dropout0.25/Cox32合并尾组/max30/patience10。教师损失为融合Cox+10×原PAMT Top2点积。记录患者数、事件数、Epoch、实际更新步数与患者暴露次数；不同规模每轮更新不同，因此是完整训练流程的样本效率曲线，不是排除了优化预算混杂的纯样本量因果效应。单种子、重复使用队列及全队列CT无标签过滤的限制保留。

单折：`.radiomics_env/bin/python tests/47_learning_curve/run.py --fold 0`；整套从test46/launch.py后台启动。结果/模型/子集成员仅在本目录，最终`results/summary.csv`为均值及样本SD，学习曲线图仅本地使用。

首轮为3种神经模型×4规模×5外折×选轮/重训=120次神经拟合，另有20个Ridge读出及其内部选择；不增加随机种子、编码器或网络。
