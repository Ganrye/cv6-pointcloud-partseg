# 法向量骨干上的 B 版纠错

阅读[实验报告](法向量组纠错实验报告.md)。这是一轮种子 42、固定 24 轮的试验，比较相同采样点上的 XYZ、XYZ+B、XYZ+法向量、XYZ+法向量+B；没有自动替换原模型。

法向量只进入冻结 PointNet 骨干，纠错头的架构和输入维度保持 XYZ 试验的 B 版不变，局部几何支路仍使用相对 XYZ。候选点改为法向量骨干自身置信度最低的 409/2048 个点，筛选仍要求新最高概率不低于原最高概率。所有设置在训练前记录于 protocol.json。

需要相邻首轮 XYZ 试验的完整缓存、固定提议缓存、XYZ 多种子试验种子 42 的候选预测、ShapeNetPart 数据、两种原骨干权重；脚本中的 study_common.py 默认使用作者本机路径。Git 不含这些大文件，仅克隆仓库不能直接启动完整试验。

执行顺序：

1. CUDA Python：`python export_features.py --split val --limit 16`，`python verify_models.py`。
2. CUDA Python：`python export_features.py --split train`，`python export_features.py --split val`。
3. CUDA Python：`python run_experiment.py`，调用 run_study.py 中的训练与评测函数，锁定权重，再自动导出测试特征并评测。
4. NumPy 环境：`python verify_results.py`；NumPy、Matplotlib 环境：`python make_report.py`。

protocol.json 是本次执行前固定的协议，包含原权重和依赖代码哈希。训练支持完整轮次后的恢复；原始特征缓存、候选点答案和恢复训练用 last.pth 只留本机，不使用 Git LFS。复算脚本独立使用混淆矩阵，检查原骨干未变化、四组采样点一致、合法标签及候选点范围；报告中的案例为评测后按极端物体选出，不能代表频率。

统一入口 run_experiment.py 还为训练锁定文件中的 checkpoint_sha256 添加相同值的 sha256 别名，兼容导出器的字段命名。原训练脚本与协议字节保持不变；原锁定文件另存 training_lock_original.json，接口处理记录在 export_compatibility.json。不要直接以旧 run_study.py 的 main 作为完整流程入口。

CSV 比例采用 0–1；报告中的提升为百分点。本轮仅一个种子，不代表法向量组已经多种子复现。
