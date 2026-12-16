# Pact v7 对比与消融补跑

使用 `data/eagle/top25/all_label_roi64.csv` 的原始五折，共 721 例、251 个 DFS 事件。已有主结果、五种融合和历史 3D ResNet-18 经逐折患者和结局核对后复用。

- 主教师采用 PAMT Top7、权重 0.1。主学生采用 KD 权重 10、温度 4，保留该配置对应的 0.7417 结果。
- 新补 GPU DeepSurv，以学习率 1e-3 的 Cox-only 训练，供单模态主表和学生消融共同使用。无 PAMT 学生沿用原 0.7606 教师，均匀读出学生使用新训练的七类 CT Token 均匀聚合教师。两组 KD 固定权重 10、温度 4，CT 学生独立初始化。
- CT 对比补跑 Elastic-Net Cox、RSF、GBSA、PC-Hazard、DeepHitSingle、3D DenseNet-121 和 3D MobileNetV2。传统模型使用已有 CUDA 实现和固定设置。Elastic-Net Cox 取 l1 ratio 0.5 的正则路径第 15 点，RSF 固定 100 棵树和最小叶 3，GBSA 固定 100 棵树、学习率 0.1、深度 2。神经模型延用已有结构和验证集选轮。3D 网络读取同队列的 64³ ROI。
- 历史 v7 ResNet-18 的预测头为 512→256→1。五折 checkpoint 均能加载到该模型，参数量为 33,117,761。历史 v8 的单层头模型参数量不适用于该行。
- 汇总输出为 CSV 和 Markdown。验证折用于选模和报告，结果属于内部验证。

从仓库根目录运行 `python 毕业论文/v7对比与消融/run.py`。设置 `--report-only` 可在训练结束后复核已保存指标并重新汇总。
