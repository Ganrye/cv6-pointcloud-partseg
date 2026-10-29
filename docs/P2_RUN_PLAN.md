# P2 基线实验设置

两组实验均使用 PointNet，2048 点、batch 16、200 轮、training seed 42、eval_seed 42、num_workers 0、FP32。XYZ 组使用坐标和已知物体类别，法向量组增加三维法向量输入。

Adam lr=0.001、weight_decay=0.0001，每 20 轮学习率减半、最低 1e-5。每轮根据验证集 Instance mIoU 更新最佳权重，使用最佳权重进行正式测试；最终状态另存 last。

两组均已完成训练。XYZ 最佳轮次 133，法向量组最佳轮次 123。测试使用 2048 点、eval_seed 42、num_votes 1、num_workers 0，完整评测 2874 个物体。

结果和实验分析见 [P2_RESULTS](P2_RESULTS.md)。
