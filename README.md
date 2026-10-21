# cv6-pointcloud-partseg

《计算机视觉》课程项目：三维点云物体部件分割。基于 [PointNet / PointNet++ PyTorch 实现](https://github.com/yanx27/Pointnet_Pointnet2_pytorch)，在 ShapeNetPart 上预测每个点的部件标签。

## 当前基线

- 支持 PointNet、PointNet++ SSG / MSG。
- 输入为 XYZ 坐标和物体类别，可通过 `--normal` 加入逐点法向量。
- 已包含数据读取、采样、中心化、尺度归一化、训练和权重评测。
- 输出 Instance mIoU、Class mIoU 和 16 个物体类别的分割结果指标。

**当前训练脚本使用 trainval 训练，每轮在 test 上评测并选择最优权重。数据已有 train / val / test 划分，但尚未采用独立验证集选模。正式对照实验前应调整为 train 训练、val 选模、test 最终评测。**

## 环境

主要依赖：Python、PyTorch、NumPy、tqdm。当前部件分割脚本直接调用 CUDA，需要可用的 NVIDIA GPU 和匹配的 PyTorch 环境。成功运行的依赖版本以小组实际记录为准。

原版代码含 `np.float` 等旧接口，新版 NumPy 下可能需要兼容性修正；本 README 不代表已完成本机环境验证。

## 数据准备

使用包含约 17,000 个物体、16 个物体类别和 50 种部件标签的 ShapeNetPart：

[课程数据下载](https://huggingface.co/datasets/cminst/ShapeNet/blob/main/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip)

解压后放在仓库根目录下，避免多套一层同名文件夹：

```text
data/
└── shapenetcore_partanno_segmentation_benchmark_v0_normal/
    ├── synsetoffset2category.txt
    ├── train_test_split/
    │   ├── shuffled_train_file_list.json
    │   ├── shuffled_val_file_list.json
    │   └── shuffled_test_file_list.json
    └── 各类别目录/（每个物体一个 .txt 文件）
```

每个物体文件的一行对应一个点：`x y z nx ny nz part_label`。物体类别由目录映射获得；训练、验证和测试按完整物体划分。

## 训练与测试

在仓库根目录运行。以下命令对应当前原版基线流程：

```bash
# PointNet：仅 XYZ
python train_partseg.py --model pointnet_part_seg --npoint 2048 --batch_size 16 --log_dir pointnet_xyz_run01

# 测试对应权重，单次前向
python test_partseg.py --log_dir pointnet_xyz_run01 --num_point 2048 --num_votes 1
```

使用法向量时，训练与测试都添加 `--normal`，并使用独立实验目录：

```bash
python train_partseg.py --model pointnet_part_seg --normal --log_dir pointnet_normal_run01
python test_partseg.py --normal --log_dir pointnet_normal_run01 --num_votes 1
```

切换模型时，将训练参数 `--model` 改为 `pointnet2_part_seg_ssg` 或 `pointnet2_part_seg_msg`。可通过 `--epoch`、`--learning_rate`、`--gpu` 等参数调整设置；训练参数列表见 `python train_partseg.py --help`。测试点数、法向量选项应与实验设置保持一致。

## 代码与输出

| 路径 | 内容 |
|---|---|
| `data_utils/ShapeNetDataLoader.py` | 数据读取、划分、归一化与采样 |
| `models/pointnet_part_seg.py` | PointNet 部件分割及损失 |
| `models/pointnet2_part_seg_*.py` | PointNet++ 部件分割 |
| `provider.py` | 数据增强工具 |
| `train_partseg.py` | 训练、逐轮评测和最优权重保存 |
| `test_partseg.py` | 加载权重并计算指标 |
| `log/part_seg/<log_dir>/` | 实验日志、代码副本和检查点 |

最优权重位于 `log/part_seg/<log_dir>/checkpoints/best_model.pth`。每次独立实验使用新的 `--log_dir`，避免脚本自动加载旧权重。当前恢复逻辑不等于完整断点续训。

## 后续完善

- 独立验证集选模，固定验证 / 测试采样。
- 增加训练 loss 记录、结果表和真实预测可视化。
- 完成 XYZ / XYZ＋法向量公平对照及失败案例分析。
- 补齐必要的续训支持和可复现环境记录。

已有模型或法向量开关属于复用功能；本组实验结果、改动和创新探索需单独记录。提交代码、配置和轻量结果即可，数据集及大权重另行保存与备份。

## 来源

上游说明见 [README_upstream.md](README_upstream.md)，代码来源说明见 [UPSTREAM.md](UPSTREAM.md)，许可证见 [LICENSE](LICENSE)。
