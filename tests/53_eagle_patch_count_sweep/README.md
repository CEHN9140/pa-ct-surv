# EAGLE Patch数量：论文教师配置对照

数量10/50/100，固定原PAMT Top2权重10。Top25参照是实验52的K2重新训练结果。其余配置、原v8五折、Outer Val选轮与实验52一致，不是Nested CV。Top100有1例候选不足100个，按预定规则使用全部实际候选，不剔除患者。

严格复用原EAGLE STAMP 2MPP/224px候选Patch和冻结CHIEF完整分数的稳定降序排名。直接读取`/home/gly001/cqj/data/lung_cancer/pathology/virchow/virchow2`的既有完整Virchow2 CLS1280特征，按同一索引选择前K个，不再提取或复制特征。已逐例校验721例全部特征哈希、原始坐标和Top25特征逐元素完全一致。不是UNI，也不是ABMIL自身TopK。若候选不足K，保留全部实际候选，记录实际数量。此次重复提取的缓存已删除，原始特征不变。

新生成的元数据/日志/配置/预测/checkpoint全部在本目录，不修改原始特征、数据划分与论文归档。不复制原始WSI或Patch PNG。每个病人按CHIEF顺序选择前K个；逐患者前向，32患者组成Cox风险集，验证和最终Train以eval固定模型评估全部指定Patch。共三组五折。

运行 `../52_pamt_topk_sweep/launch.py --kind patches`。缓存核验日志为`logs/prepare.log`，各组训练日志为`logs/patches_K.log`，状态为`status.json`。训练完成自动汇总；不自动push。
