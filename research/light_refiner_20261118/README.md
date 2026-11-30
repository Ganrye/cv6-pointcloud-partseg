# 轻量纠错模型首轮实验（2026-11-18）

阅读[实验报告](轻量纠错模型首轮实验报告.md)。主结果与固定末轮诊断分开，避免把未通过条件的权重当成可用改进。

训练运行环境：`F:/envs/cv-lab/Scripts/python.exe`，PyTorch CUDA、NumPy；绘图与独立复核使用全局Python的NumPy、Matplotlib。固定RTX 4060、种子42。无需额外安装或付费服务。

顺序执行：

1. `python rank_diagnosis.py`
2. GPU Python：`python export_features.py --split val --limit 16`，`python verify_models.py`
3. GPU Python：`python export_features.py --split train`，`python export_features.py --split val`
4. GPU Python：`python train_refiners.py --variant all`
5. GPU Python：`python lock_diagnostic.py`，`python export_features.py --split test`
6. GPU Python：`python evaluate_locked.py`，`python diagnose_queries.py`
7. 全局Python：`python compare_previous_proposals.py`，`python summarize_categories.py`，`python verify_experiment.py`，`python make_report.py`

已有完整缓存和模型时不必重训。导出支持按完成批次续传，训练支持完成轮次后的恢复；复现诊断锁定应使用新实验目录，锁定脚本会拒绝在测试评测后改写。

大文件缓存仅供本机训练，不上传Git或Git LFS；小模型权重、脚本、报告可单独保存。CSV为UTF-8 BOM，比例以0到1表示。
