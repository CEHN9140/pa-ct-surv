# 门控残差教师验证

B、C、D 对应 Test58 的均匀读出、Cross-Attention、Cross-Attention + PAMT。Gated 使用 Cross-Attention 与共享 Value/输出投影所形成的均匀读出，逐 Query 做凸插值。门为单个 sigmoid 标量，初始值 0.20。Gated 和 C 均以融合 Cox 训练，D 使用原版 PAMT Top2、权重 10。四组从头联合训练。

使用 Test77 的 v8 折内分割方法。每个外层训练折先进行 80/20 事件分层 FIT/STOP，选择 STOP C-index 最佳轮次，再以相同种子在完整外层训练折从头拟合。两个阶段分别只使用其训练患者拟合标准化。外层验证仅在拟合完成后评价。固定种子 123，Adam、学习率 1e-4、权重衰减 5e-4、Cox 风险集批大小 32、最多 30 轮和 STOP 耐心 10。

`historical_paired.csv` 对比原 Test58 教师和其对应学生的五折结果。原结果按外层验证选轮，供历史诊断。新的四组用于匹配的内层选轮比较。
