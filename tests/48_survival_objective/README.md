# Test48：Cox与分段常数风险的单模态对照

仅病理EAGLE Top25普通ABMIL与CT413 DeepSurv，各比较C0 Cox32、C1 Cox128、C2分段PH、C3分段非PH。四组保持原网络主体和新初始化策略。固定区间(0,24]、(24,60]、(60,∞)，单位月；各Outer Train三个区间约有100/67/30事件，实际FIT还检查每段至少10事件。不用Outer Val选择切点。

C2为log λ_ik=α_k+r_i，C3为α_k+r_ik；只改最后风险层与损失。C3初始各行复制相同标量头，C2/C3初始函数一致，梯度测试验证共同主体梯度一致。α以FIT事件数/暴露时长平滑初始化，之后联合训练；不是加载单模态权重。使用真实右删失连续时间似然mean[Σexp(logλ)d−event×logλ_event]，不是把删失当未复发分类。此为一般PCH模型的exp参数化实现，不是pycox全部设置复现。

全部在Outer Train内80/20 FIT/STOP以C-index选Epoch，再新初始化完整训练折重训；最多30轮、patience10、Adam1e-4、WD5e-4、dropout0.25。C1每轮更新数少于C0，变化包括风险集与更新预算，记录而不宣称纯风险集因果效应。C2/C3同用32患者似然批次，比较重点是同似然下PH限制的差异。Cox与PCH原始loss的尺度和定义不同，不按其数值大小判断模型优劣。

所有最终排序统一为负的0–60月精确RMST。Cox概率用Train-only Breslow基线；PCH直接积分。AUC/Uno采用相应时间点累计风险（等价于事件概率排序，避免1−S饱和），Brier/IBS用生存概率。报告36/60月AUC/Brier、IBS6–60月、Uno24/36/60、60月内Antolini动态一致性、Train/Val C-index与EE/EC。概率评价把结局行政删失于61月，仅为≤60月评价保持训练删失支持，不改变完整结局C-index。IPCW始终拟合Train。校准分组边界取Train预测五分位，Val组的KM风险与在险数保存；超出组内可识别随访支持的点记NaN，不伪造外推校准。

单折：`.radiomics_env/bin/python tests/48_survival_objective/run.py --fold 0`。整套从test46入口后台启动；2模态×4目标×5外折×选轮/重训=80次神经拟合。模型、患者级概率与校准图本地保存；全部结束才汇总。没有新教师、学生或概率KD，后续是否扩展需先看这些对照。

参考：[pycox PC-Hazard](https://github.com/havakv/pycox)、[scikit-survival评价](https://scikit-survival.readthedocs.io/en/v0.25.0/user_guide/evaluating-survival-models.html)。使用既有0.25.0环境，不升级为新版。
