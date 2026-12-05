# Test61：单模态与融合梯度协调

新独立测试，不修改主流程、论文或既有实验。原v8五折721例/251事件，固定EAGLE Top25 Raw Virchow2与413维Radiomics。所有模型从新初始化开始，不加载项目已训练单模态权重。20次联合教师训练＋10次同结构独立分支参考，全部GPU。

## 同结构、同初始化

融合函数严格保持Test58-B：病理ABMIL输出256维；七类CT Token→共同Value/输出仿射→MeanPool得到256维；两者进入原融合头。PA风险头读取病理256维。CT风险头改为直接读取上述后投影CT256维；此前Test58的未监督CT头读取的是投影前Token均值，不能用于本轮实际融合特征的辅助监督。改变头的输入不改变融合函数与共同初始化。

encoder分组：PA compression/attention/post_compression，CT七类编码器＋Value/输出映射。两风险头与融合头单独分组。保留未使用的Q/K切片、Query投影等以匹配原初始化，不声称实例总参数均参与有效计算。

## 四组与两个参考

- A：仅融合Cox，encoder接收gF，单模态头无监督（梯度置零保持原零辅助损失的WD行为）。
- B：LP＋LC＋LF；各encoder梯度为g_primary＋gF。
- C：LP＋LC用于encoder，LF仅更新融合头。完整计算gF供诊断，但不将其送入encoder；这与detach融合输入的梯度路由等价，不冻结encoder，亦不加载独立模型初始化。
- D：各encoder独立计算`gF_tilde=gF-min(0,dot(gF,gP))/(norm(gP)^2+1e-12)*gP`，更新`gP+gF_tilde`。单模态头只由自身Cox更新；融合头始终由LF更新。
- P_only/CT_only：相同结构的对应分支从新初始化独立学习，仅相应单模态Cox参与更新，作为对照，不用于教师初始化。为了匹配dropout RNG机会，前向仍计算完整结构，其他分支和融合头的梯度为空。

所有系数固定1，不搜索。原始数据梯度排除WD；Adam仍为lr1e-4、WD5e-4、dropout0.25、seed123、Cox32尾部合并、最多30epoch、patience10。实际Adam步包含一阶/二阶动量和耦合WD，不能因投影后数据梯度非冲突就保证实际步或验证损失不受损。

记录每个Cox batch的原始梯度余弦、冲突率、范数、投影后的夹角及移除分量，以及实际参数位移与单模态梯度的内积/余弦。PA/CT分别投影，不跨branch混合；只处理encoder，heads不投影。原始step记录仅本地，发布按epoch/fold聚合。

A的单模态头未训练，其头部指标和g_primary方向不代表经过学习的单模态风险；它们只作原始诊断，不能据此断言A丢失信息。信息保留的主要比较是B/C/D已训练头与同结构独立参考。所有最终指标在同一checkpoint的eval模式重算。

## 评价边界

联合教师按Outer Val融合C-index选轮；独立参考按各自Val C-index选轮，均非Nested。比较分支能力存在选轮目标不同的限制，不能当纯模块因果贡献。记录全部epoch的分支C-index作为辅助描述，不用分支最优Val另选教师模型。

五折固定、单seed，队列已反复探索。配对区间仅条件于固定预测，未覆盖重训、选轮、多重比较。检测到训练梯度冲突不等于它造成泛化瓶颈，训练损失方向也不等于“有效预后知识”。本轮不增加新残差或对齐损失，以免混杂优化干预。

运行：`.radiomics_env/bin/python tests/61_gradient_coordination/launch.py`。完成核验后只push代码、配置、无患者标识汇总，权重/患者预测/大日志/图像全部本地保留。

普通A/B使用总损失常规反传，C对primary总损失反传并仅给融合头分配融合梯度，D手工组装投影梯度；各任务梯度另用于诊断。训练配置保留启动时源码哈希，最终verification.json记录分析脚本当前哈希。

结果解释见[findings.md](findings.md)，完整指标见[report.md](report.md)。按选中epoch分层的梯度统计另见gradient_selected_summary.csv和gradient_phase_by_fold.csv；隔离组轨迹核验见isolation_trajectory_audit.csv。
