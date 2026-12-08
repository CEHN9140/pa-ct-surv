# Test75：加强SurvRNC监督的两组补充验证

A：复用Test65原PAMT最佳教师，beta0。D：复用Test74 beta1。
E/F：beta10/30，各五折GPU从头联合训练，共10次新训练。

严格只改变beta：models.py、survrnc.py、trainer.py、train.py与Test74字节一致。损失温度2、不确定关系权重0.5、原256维特征无额外归一化、无新增投影或头。沿用论文分母的单视图适配，官方源码差异见SOURCE_REVIEW.md。
EAGLE Top25+Virchow2、CT Radiomics413维训练折Zscore、v8原五折721人251事件、Cross-Attention tau1、Token Concat+Max Pool、PAMT Top4 lambda0.1。
seed123，Adam lr1e-4、WD5e-4、dropout0.25、Cox batch32、最多30epoch、patience10、Outer Val首个最佳C-index选轮。新模型全部从头训练，不加载项目单模态权重。

记录原有四项指标、EE/EC、每epochTrain/Val eval RNC、同一患者特征上的Cox与RNC梯度范数、EE特征距离/事件时间差Spearman，以及冻结特征Ridge-Cox。
补充实际加权RNC/Cox梯度比：折内梯度范数均值之比、每步比值中位数。它们不是整个网络的参数更新贡献。沿用Test74监控，不修改训练梯度或优化器。
Ridge使用同一训练折内三折alpha选择、FIT-only scaler；表征编码器已由完整Outer Train学习并用Outer Val选轮，故它是条件读出诊断，不是严格Nested编码器验证。CPU拟合Ridge；教师训练及回放全部GPU。

启动前运行test_survrnc.py和test_trainer.py的CPU/GPU检查；launch.py并行后台启动10个GPU worker。完成自动汇总并回放20模型40组预测与指标。
原模型、适配损失和训练器文件须与Test74保持一致；参考checkpoint/metric文件记录哈希；本轮主流程和毕业论文结果不变，不自动扩大beta搜索。
单种子、既有Outer Val反复探索及历史参数筛选限制均保留。若特征更有序但验证预测没有提高，不将其当作获得更多可泛化预后信息的证据。
原始数据、权重、患者预测和大日志不上传。
