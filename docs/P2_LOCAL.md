# P2 运行环境与入口

本次环境：Python 3.11.17，PyTorch 2.7.1+cu128，CUDA runtime 12.8，NumPy 2.4.6，Matplotlib 3.11.2，tqdm 4.70.1；GPU 为 RTX 5070 Ti Laptop 约 12 GB。

在启用相应 Python 环境后，从项目根目录执行训练、测试和暂停续训命令。数据目录为 data/shapenetcore_partanno_segmentation_benchmark_v0_normal。

训练使用 --seed 42，评测使用 --eval_seed 42；新实验使用新 --log_dir。续训增加 --resume，恢复模型、优化器、随机状态和批次进度。

运行检查：`python -m unittest discover -s tests -v`。正式实验配置见 P2_RUN_PLAN.md。
