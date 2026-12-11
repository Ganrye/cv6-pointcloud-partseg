# 暂停与续训

在启用项目 Python 环境后，从根目录执行：

```powershell
python tools/control_p2.py status
python tools/control_p2.py pause
python tools/control_p2.py resume --minutes 75
```

resume 默认运行 75 分钟后自动保存并暂停；可通过 --minutes 指定时长。`scripts/windows/` 中的三个 cmd 文件使用当前环境的 python，分别查看状态、暂停和恢复。

正常暂停在当前完整批次更新结束后，保存模型、优化器、随机状态、批次顺序和累计指标，再退出。确认进程退出后可关闭设备。批次级恢复要求 num_workers=0；每 100 个批次及每轮结束保存 last。强制结束时从最近保存的位置恢复。

best 用于验证选模与正式测试，last 用于恢复训练。本次两组基线均已完成 200 轮。

## 控制脚本的适用范围

上述控制脚本面向 Windows 上的原始 A/B 队列，使用固定目录 `A_xyz_seed42_20261026`、`B_normal_seed42_20261026`，总轮数为 200。已完成的实验会跳过；缺少检查点时会开始训练。运行前先确认目录与权重。

接收交接包后，测试使用 best，追加训练使用 last。若另起实验目录或追加到 200 轮以上，请直接调用 `train_partseg.py`，按交接包 README 的复制步骤准备检查点，再指定 `--resume` 和新的总轮数。不要用队列恢复命令代替这一流程。
