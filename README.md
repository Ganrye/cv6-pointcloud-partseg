# cv6-pointcloud-partseg

《计算机视觉》课程项目：在 ShapeNetPart 数据集上进行三维点云物体部件分割，为每个点预测部件标签。支持 PointNet、PointNet++ SSG / MSG，输入为 XYZ 坐标与物体类别，可选加入法向量；评测输出点准确率、Class mIoU、Instance mIoU 和各物体类别的 mIoU。

基于 [PointNet / PointNet++ PyTorch 实现](https://github.com/yanx27/Pointnet_Pointnet2_pytorch)。来源与许可证见 [UPSTREAM.md](UPSTREAM.md)、[LICENSE](LICENSE)。

## 环境

使用项目根目录的 `.venv`：Python 3.11、PyTorch 2.5.1（CUDA 12.1）、NumPy 1.23.5、tqdm 4.67.1。训练和测试需要 NVIDIA GPU，当前入口直接使用 CUDA。

以下命令均在**项目根目录的 PowerShell** 中执行：

```powershell
# 首次创建环境；已有 .venv 时跳过（需已安装 Python 3.11）
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 检查依赖与 GPU
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

GPU 检查应输出 `True`。以下命令直接使用项目解释器，无需激活环境。原版评测含 `np.float`，请保持 `requirements.txt` 中的 NumPy 版本；显存不足时减小 `--batch_size`。

## 项目结构

```text
cv6-pointcloud-partseg/
├── train_partseg.py          # 训练入口：训练、逐轮评测、保存最优权重
├── test_partseg.py           # 测试入口：加载已有权重并计算指标
├── models/                  # PointNet / PointNet++ 模型与损失
├── data_utils/
│   └── ShapeNetDataLoader.py # 数据划分、采样、归一化和读取
├── provider.py              # 训练数据增强
├── requirements.txt         # 环境依赖
├── data/
│   └── shapenetcore_partanno_segmentation_benchmark_v0_normal/
│       ├── synsetoffset2category.txt
│       ├── train_test_split/ # train / val / test 的 JSON 列表
│       └── 02691156/ ...     # 各类别目录，物体文件为 .txt
├── log/part_seg/             # 各实验的日志、代码副本和权重
└── .venv/                   # 本地 Python 环境
```

数据每行格式为 `x y z nx ny nz part_label`。数据目录名固定，避免多套一层同名文件夹。环境、数据和训练输出均被 Git 忽略。

## 项目入口与运行

| 入口 | 用途 | 关键参数 |
|---|---|---|
| `train_partseg.py` | 从数据集训练模型，并保存最优权重 | `--model`、`--epoch`、`--batch_size`、`--npoint`、`--log_dir` |
| `test_partseg.py` | 加载指定实验的权重，在 test 上评测 | `--log_dir`、`--batch_size`、`--num_point`、`--num_votes` |

### 1. 先运行一轮，检查完整流程

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 1 --batch_size 4 --npoint 2048 --log_dir pointnet_xyz_check
```

这会使用完整 trainval 划分，完成一轮训练和 test 评测，并将结果保存到 `log/part_seg/pointnet_xyz_check/`。一轮结果仅用于确认流程，不代表模型最终性能。

### 2. 正式训练

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 251 --batch_size 4 --npoint 2048 --log_dir pointnet_xyz_run01
```

每次独立实验使用新的 `--log_dir`。脚本会尝试加载同名目录中的旧权重，但当前逻辑不支持完整恢复优化器等训练状态。

#### 训练指令参数

命令中的 `train_partseg.py` 是训练入口，后面的 `--参数名 值` 控制本次实验；未填写的参数采用下表默认值。上面的示例将 batch size 改为本机已经验证的 `4`，脚本默认值仍是 `16`。

| 参数 | 默认值 | 含义与使用方式 |
|---|---|---|
| `--model` | `pointnet_part_seg` | 网络结构名称，对应 `models/<名称>.py`；可选的部件分割模型见下表。新模型应使用新的实验目录。 |
| `--epoch` | `251` | 训练循环的目标总轮数，不是额外增加的轮数。新实验用 `--epoch 1` 检查流程；已有权重时的起始轮次见下文。 |
| `--batch_size` | `16` | 每批物体数，同时用于训练和训练中的逐轮 test 评测。每个物体包含 `--npoint` 个点；显存不足时减小。本机已验证 `4`。训练会丢弃最后不足一批的样本。 |
| `--npoint` | `2048` | 每个物体采样的点数，用于训练和逐轮评测；例如 `--npoint 2048`。点数越多通常越占显存。 |
| `--normal` | 关闭 | 加入法向量：输入由 XYZ 三维变为 XYZ＋法向量六维。它是开关，直接写 `--normal`，后面不跟 `True`；不写表示仅用 XYZ。 |
| `--log_dir` | 按当前日期时间生成目录名 | 实验名称，例如 `pointnet_xyz_run01`，实际目录为 `log/part_seg/pointnet_xyz_run01/`。用于保存日志和权重，也决定是否尝试加载旧权重；填写目录名，不是 `.pth` 文件路径。省略时生成 `YYYY-MM-DD_HH-MM` 名称。 |
| `--gpu` | `0` | 使用的 NVIDIA GPU 编号，本机单卡使用 `--gpu 0`。当前脚本没有 CPU 选项，也未实现多卡并行训练。 |
| `--optimizer` | `Adam` | 优化器，填写 `Adam` 或 `SGD`，注意大小写。当前代码只有精确匹配 `Adam` 才进入 Adam 分支，其他字符串都会进入 SGD 分支；SGD 的 momentum 固定为 `0.9`。 |
| `--learning_rate` | `0.001` | 初始学习率，例如 `--learning_rate 0.001`；训练过程中按 `--step_size` 和 `--lr_decay` 调整。 |
| `--decay_rate` | `0.0001` | Adam 的权重衰减系数（`weight_decay`），用于正则化。当前 SGD 分支没有使用此参数。它不是学习率衰减率。 |
| `--step_size` | `20` | 每隔多少个 epoch 调整一次学习率，同时控制 BatchNorm momentum 的调整周期；应为正整数。 |
| `--lr_decay` | `0.5` | 每次调整时，学习率乘以该系数。默认表示每隔 20 个 epoch 减半，最低为 `0.00001`。 |
| `-h` / `--help` | — | 打印参数帮助并退出，不执行训练。 |

学习率实际按 `max(learning_rate × lr_decay ** (epoch // step_size), 0.00001)` 计算，其中 `epoch` 从 0 开始。使用默认设置时，前 20 轮为 `0.001`，第 21 轮起为 `0.0005`。

切换模型只需修改 `--model`：

| 模型 | 参数值 |
|---|---|
| PointNet | `pointnet_part_seg` |
| PointNet++ SSG | `pointnet2_part_seg_ssg` |
| PointNet++ MSG | `pointnet2_part_seg_msg` |

使用法向量时，在训练和测试命令中都添加 `--normal`，并为该实验使用独立的 `--log_dir`。

#### 新训练与加载旧权重的区别

`models/` 中的 `.py` 文件定义网络结构，训练学到的参数存放在 `log/part_seg/<log_dir>/checkpoints/best_model.pth`。

- **从头训练：** 使用新的 `--log_dir`，例如将 `pointnet_xyz_run01` 改为 `pointnet_xyz_run02`。
- **尝试接着训练：** 使用已有实验的 `--log_dir`，并保持 `--model` 和 `--normal` 与原实验一致；脚本会读取其中的 `best_model.pth`。如果无法加载，当前代码会捕获异常并从头训练，启动日志中的 `Use pretrain model` 才表示加载成功。
- **当前恢复逻辑有限：** 只恢复模型参数和检查点里的 epoch，没有恢复优化器状态、随机状态或历史最优指标；从保存的零基 epoch 本身重新循环，会重复该轮。起点是最优权重对应的轮次，可能早于上次训练的最后一轮。`--epoch 200` 表示循环目标上限为 200，不是再训练 200 轮。

例如，已有 `pointnet_xyz_run01` 时，下面命令会尝试加载其权重并训练到目标轮数：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 300 --batch_size 4 --npoint 2048 --log_dir pointnet_xyz_run01
```

每次 Instance mIoU 达到本次运行的新最优值时，脚本覆盖保存 `best_model.pth`，不会保存每一轮的全部权重。重新运行时历史最优指标会重置，因此同名目录继续训练可能覆盖原有最优文件；需要保留的权重请先另行备份。

### 3. 测试已有权重

先测试上面的一轮检查实验：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_check --batch_size 8 --num_point 2048 --num_votes 1
```

测试正式训练结果时，将 `--log_dir` 改为 `pointnet_xyz_run01`。测试入口自动从实验日志推断模型；测试点数、法向量选项应与训练保持一致。`--num_votes 1` 表示单次前向评测。

#### 测试指令参数

测试只加载权重进行推理和统计指标，不更新模型参数，也不会继续训练。测试的 batch size 可以与训练不同。

| 参数 | 默认值 | 含义与使用方式 |
|---|---|---|
| `--log_dir` | **必填** | 要测试的实验名称。例如 `pointnet_xyz_run01` 会加载 `log/part_seg/pointnet_xyz_run01/checkpoints/best_model.pth`；填写实验目录名，不是完整目录或 `.pth` 路径。 |
| `--batch_size` | `24` | 每批测试的物体数，只影响推理时的分批与显存占用。本机已验证 `8`，无需与训练的 batch size 相同。 |
| `--num_point` | `2048` | 每个测试物体采样的点数；对应训练的 `--npoint`，建议使用相同值以保持评测设置一致。 |
| `--normal` | 关闭 | 是否使用 XYZ＋法向量，必须与训练权重对应的输入通道一致。训练用了 `--normal`，测试也要加；训练仅用 XYZ，测试也不加。 |
| `--gpu` | `0` | 用于推理的 NVIDIA GPU 编号，本机使用 `--gpu 0`。 |
| `--num_votes` | `3` | 对同一批采样点执行多少次前向传播，再平均分割得分；必须为正整数。`1` 表示单次推理，增大数值会增加耗时，未必提升结果；它不表示重新采样次数或训练轮数。 |
| `-h` / `--help` | — | 打印参数帮助并退出，不执行评测。 |

测试没有 `--model`、`--epoch`、`--learning_rate` 或 `--optimizer` 参数。当前代码从实验 `logs/` 目录的第一个日志文件名推断模型，再用项目 `models/` 中的结构加载权重；请保留对应日志、保持模型代码兼容，并避免在同一实验目录混用不同模型。如果只有一个单独的 `.pth` 文件，当前测试入口不能直接通过参数指定它。

训练与测试参数的对应关系：

| 训练设置 | 测试如何填写 |
|---|---|
| `--log_dir experiment_a` | 使用相同的 `--log_dir experiment_a`，即可找到该次实验的权重。 |
| `--model pointnet_part_seg` | 测试不填写 `--model`，从实验日志推断；网络结构必须与权重匹配。 |
| `--npoint 2048` | 建议填写 `--num_point 2048`；注意参数名称不同。 |
| 使用 / 不使用 `--normal` | 测试必须保持相同的法向量开关。 |
| `--batch_size 4` | 测试可以使用 `--batch_size 8`，根据可用显存调整。 |

例如，使用法向量的一组训练与测试命令为：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --normal --epoch 251 --batch_size 4 --npoint 2048 --log_dir pointnet_normal_run01
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_normal_run01 --normal --batch_size 8 --num_point 2048 --num_votes 1
```

直接测试本机已经生成的一轮检查权重：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_check_20261022 --batch_size 8 --num_point 2048 --num_votes 1
```

结果会打印在终端并追加到该实验的 `eval.txt`，包括点准确率、平均部件准确率、Class mIoU、Instance mIoU 和各物体类别 mIoU。当前测试入口不生成逐点着色图或三维可视化。

每个实验的主要输出：

```text
log/part_seg/<log_dir>/
├── checkpoints/best_model.pth # 最优权重
├── logs/<model>.txt          # 训练日志与逐轮指标
└── eval.txt                  # 独立测试的指标
```

查看全部参数：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --help
.\.venv\Scripts\python.exe test_partseg.py --help
```

**实验划分注意：** 当前上游流程使用 trainval 训练、test 选模。本机数据的 train/val、train/test、val/test 列表分别有 9、23、3 个重复物体；正式对照实验前需处理划分重叠，并改为 train 训练、val 选模、test 最终评测。

**2026-10-22 测试：** 已完成 PointNet XYZ 一轮训练（trainval 13,998 个物体，2048 点，batch size 4）、权重保存及独立全量测试（2,874 条记录，batch size 8）。独立测试准确率 83.76%、Class mIoU 61.04%、Instance mIoU 67.66%。
