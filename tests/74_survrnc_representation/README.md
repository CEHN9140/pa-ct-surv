# Test74：Survival-aware Representation Learning

先核对SurvRNC官方源码再迁移；来源、固定版本和发现的论文/代码分母差异见SOURCE_REVIEW.md、official_source.json及vendor/。

A复用Test65最佳教师；B/C/D新增beta0.01/0.1/1各五折，共15次新GPU训练。保留原模型参数量、特征、融合方式与PAMT。模型均从头联合训练，不加载项目单模态权重。
同原v8五折721人251事件；EAGLE Top25 Virchow2原特征、Radiomics413维训练折Zscore；Cross-Attention tau1、Token Concat+Max Pool、风险头256→128→1；PAMT Top4权重0.1。
seed123，Adam lr1e-4、WD5e-4、dropout0.25、Cox batch32、最多30epoch、patience10、Outer Val C-index首个最佳epoch选模，非Nested CV。

本地训练器在积累32人风险批次（尾批沿用原规则）后，用未detach的原256维患者特征计算SurvRNC；损失温度2、不确定关系权重0.5、事件少于3时跳过辅助损失。数据不复制、不做双视图增强，不增加头或投影。
单视图损失按论文分母实现，并对官方删失关系表进行原样数值核对；与官方ProgRnCLoss差异已明确记录，不能称为完全复现。

记录四项常规指标、EE/EC、每epoch固定模型Train/Val RNC、同一特征张量上的Cox/RNC梯度范数、事件患者特征距离与时间差Spearman；最终进行冻结表征Ridge-Cox诊断。
Ridge在训练折内三折选alpha1/10/100/1000/10000，每次FIT-only StandardScaler。其表征来自已在完整Outer Train学习并按Outer Val选轮的教师，因此只是条件读出诊断，不能称整个流程严格Nested CV。Ridge统计拟合在CPU，所有教师训练和回放强制GPU。

运行test_survrnc.py、test_trainer.py（加--gpu检查GPU），再运行launch.py后台并行启动15个训练worker。完成后自动汇总、冻结读出，并回放审计20模型40组Train/Val预测和指标。测试明确验证beta0两epoch与原训练器选中checkpoint完全相同。
原始特征、患者级数据、权重及本地图片不上传；不干扰主流程、毕业论文和既有实验。
