# cv6-pointcloud-partseg

《计算机视觉》课程项目：在 ShapeNetPart 数据集上进行三维点云物体部件分割，为每个点预测部件标签。支持 PointNet、PointNet++ SSG / MSG，输入为 XYZ 坐标与物体类别，可选加入法向量；评测输出点准确率、Class mIoU、Instance mIoU 和各物体类别的 mIoU。

**两条路线各自训练和推理**。仅输入 XYZ 时使用 [四专家门控与双分支几何融合](#四专家门控与双分支几何融合)（`xyz_fusion`）。六通道输入使用 [法向量路线](#法向量路线)（`normal_b` 或 `normal_fusion`），支持局部复判与 40 维裁决、四专家门控与镜像校正两组独立实验。

训练、验证和测试划分在物体层面互不重叠。常规模型使用 train 训练、val 选模和 test 测试。XYZ 门控使用验证集中的 930 件物体拟合，余下 937 件用于复核。法向量门控使用全部 1,867 件验证物体拟合。测试集此前参与过错误分析。详见[法向量复测与消融记录](docs/normal_fusion.md)。

基于 [PointNet / PointNet++ PyTorch 实现](https://github.com/yanx27/Pointnet_Pointnet2_pytorch)。来源与许可证见 [UPSTREAM.md](UPSTREAM.md)、[LICENSE](LICENSE)。

## P4 交付

- [中期基线复测与五组案例](results/p4_20261030/README.md)。
- [后期最终模型可视化与案例分析](results/p4_final_20261216/README.md)：灯具改善、包袋误改的配对数据、图表、统计和核验脚本；最终预测由组员导出，本部分未在第二台设备上复测最终模型。
- [P4 工作记录](docs/P4_RESULTS.md)。PPT在本机单独共享。

## 双击演示

Windows 下双击根目录的 **运行项目演示.cmd**，或直接在浏览器打开 [离线演示页](assets/demo.html)。页面读取同目录的 `demo_samples.js` 和 `part_names.js`，使用已保存的真实预测，离线即可展示。拖动任一视图同步旋转，滚轮缩放，左右方向键切换类别。选择“错误对照”可查看两种预测中标红的错点。

三栏依次展示真实标注、该路线的 PointNet 基线和四专家结果。仅坐标时右栏为“四专家门控与双分支几何融合”，加入法向量后右栏为“四专家门控与镜像校正”。顶部指标来自全部 2,874 个测试物体。演示按纯 XYZ 的物体 IoU 变化，在每类中选取增幅最大、变化居中和降幅最大的物体，共 48 例。两条路线展示相同物体的同一组 2,048 个点。

### 交互式点云查看器

双击 `打开全量点云查看器.cmd` 默认打开本机的 `log/p3_viewer/index.html`，可浏览 16 类全部 2,874 件测试物体。点“返回精选”可切换到 160 件样例，再点“查看全量”返回，切换时保留所选路线。若本机没有全量文件，脚本会打开 [精选页](docs/index.html)。两页均内嵌点云、真实标注和预测，无需启动 Python 服务。

左上角可切换 **仅 XYZ** 和 **XYZ + 法向量**。默认按右栏四专家结果的物体 IoU 降序排列，切换路线时保留当前物体。选择“提升最大优先”可查看增幅最大的案例。拖动、滚轮同步控制三栏视角，点击“错误对照”查看红色错点。搜索支持物体名称、编号、原始 ID 和[部件中文名](assets/part_names.js)。

每类按 XYZ 四专家相对基线的物体 IoU 变化选取两端、上下四分位和中位附近的 5 件样例，再补入其余物体中最终 IoU 最高的 5 件。精选样例偏向高分。展开“全测试集模型对比”可分别查看 PointNet、局部复判加 40 维 MLP、四专家的完整测试结果。XYZ 三组实例 mIoU 为 82.8012%、84.1982%、85.5345%，法向量三组为 83.8679%、84.4289%、85.1946%。法向量四专家采用本机 `normal_fusion` 的逐点预测，论文存档 85.2183% 单列说明，见[复测记录](docs/normal_fusion.md)。

### 直接在当前仓库发布

1. 确认有权公开展示并分发这些点云。页面内嵌可提取的坐标、标签及预测，详见 [ShapeNet 使用条款](https://huggingface.co/spaces/ShapeNet/README/blob/main/TERMS.md)。
2. 将 `docs/index.html` 和 `docs/.nojekyll` 一起推送到发布分支。打开 **Settings → Pages → Build and deployment**，选择 **Deploy from a branch**，选刚推送的分支和 **/docs**，点击 **Save**。该目录的其他文件也会发布。详见 [GitHub Pages 发布设置](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)。
3. 部署完成后点击 **Visit site**。本仓库的默认地址为 [在线点云演示](https://ganrye.github.io/cv6-pointcloud-partseg/)。后续更新同一发布分支的 `docs/index.html` 即可。线上展示 160 件样例，无需上传 `log/`、权重或训练数据目录。

<details>
<summary>从正式测试结果重新生成四专家对比页面</summary>

在项目根目录运行以下 PowerShell 命令。[导出脚本](tools/viewer/export_fusion_html.py) 读取两条路线各三次正式评测的 `all_predictions`，核对物体标识、坐标、点顺序、真值和指标。只选择开启镜像校正的法向量融合结果。已有完整预测时直接执行最后一条命令。

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_b --b_policy baseline --batch_size 8 --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_b --b_policy learned --batch_size 8 --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir xyz_fusion --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_b --normal --b_policy baseline --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_b --normal --b_policy learned --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_fusion --normal --save_all_predictions
.\.venv\Scripts\python.exe -m tools.viewer.export_fusion_html --all-pages
```

`--all-pages` 同步刷新 `docs/index.html`、`log/p3_viewer/index.html`、`assets/demo_samples.js` 和 `deliverables/` 下的现场演示、全量副本、文件导入页。省略该选项只生成精选页。用 `--per-category 0 --output log/p3_viewer/index.html` 可以单独生成全量页。用 `--log_dir` 和 `--normal_log_dir` 分别指定两条路线已导出全部预测的融合实验。

</details>

## 环境

使用项目根目录的 `.venv`：Python 3.11、PyTorch 2.5.1（CUDA 12.1）、NumPy 1.23.5、tqdm 4.67.1、Matplotlib 3.8.4。训练和测试需要 NVIDIA GPU，当前入口直接使用 CUDA。

以下命令均在**项目根目录的 PowerShell** 中执行：

```powershell
# 首次创建环境；已有 .venv 时跳过（需已安装 Python 3.11）
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 检查依赖与 GPU
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

GPU 检查应输出 `True`。以下命令直接使用项目解释器，无需激活环境。请按 `requirements.txt` 安装固定版本，以保持采样和绘图环境一致；显存不足时减小 `--batch_size`。

## 项目结构

```text
cv6-pointcloud-partseg/
├── train_partseg.py         # 训练入口，在 val 上选最佳权重
├── test_partseg.py          # 测试入口，加载权重并导出指标和预测
├── 运行项目演示.cmd          # 离线并排展示真实标注、基线与最终结果
├── 打开全量点云查看器.cmd     # Windows 双击打开 P3 查看器
├── partseg/                 # 训练和测试共用的实现
│   ├── partseg_engine.py    # 每轮训练、推理与指标计算
│   ├── fusion_training.py   # 冻结专家，训练三个种子的逐点门控
│   ├── acceptance_training.py # 训练集内部选轮并复训法向量 40 维裁决器
│   ├── training_state.py    # 随机状态、批次顺序与断点恢复
│   └── experiment_utils.py  # 日志、源码快照、图表和报告
├── models/                  # 分割模型与损失
│   ├── pointnet_part_seg_b.py       # PointNet、局部复判 B 和 40 维裁决器
│   ├── pointnet_part_seg_fusion.py  # XYZ 双分支融合与已有标签约束
│   ├── pointnet_part_seg_normal_fusion.py # 法向量四专家与镜像校正
│   └── xyz_fusion/          # 共用视觉、坐标检索与门控工具，另含 XYZ 专用的空间与几何网络
├── data_utils/              # ShapeNetDataLoader.py 读取与采样，provider.py 做数据增强
├── tools/                   # P2 队列、P3/P4 专项分析与交付工具
│   ├── package_xyz_fusion.py # 从已训练组件一次性打包正式权重
│   ├── package_normal_fusion.py # 单独打包两组法向量权重
│   ├── build_xyz_bank.py     # 按主干输入通道分别生成训练检索库
│   ├── evaluate_normal_ablation.py # 同点配对评测法向量实验与消融
│   ├── analysis/            # 重绘训练曲线、导出评测表、对比两次评测、分析部件
│   └── viewer/              # 点云页面导出、查看器启动程序与 HTTP 服务
├── scripts/windows/         # P2 训练队列快捷命令：状态、暂停、恢复
├── research/                # 局部复判等研究实验，按实验目录组织
├── results/                 # 已归档的 P2、P3、P4 报告、表格与示例图
├── docs/                    # 交互式展示首页、实验协议与操作说明
├── assets/                  # 网页报告与点云查看器模板
├── tests/                   # 数据协议、训练恢复、评测与工具测试
├── requirements.txt         # 训练、测试与可视化依赖
├── requirements-analysis.txt # 可选的几何分析依赖
├── data/shapenetcore_partanno_segmentation_benchmark_v0_normal/
│   ├── synsetoffset2category.txt
│   ├── train_test_split/    # train / val / test 的物体清单
│   └── 02691156/ ...        # 各类别的点云 TXT 文件
├── log/part_seg/            # 本地实验的权重、训练记录与测试输出
└── .venv/                   # 本地 Python 环境
```

数据每行格式为 `x y z nx ny nz part_label`。数据目录名固定，避免多套一层同名文件夹。环境、数据和训练输出均被 Git 忽略。

从项目根目录运行训练和测试脚本。分析工具使用 Python 模块名启动，下面的命令可查看各入口的参数。

```powershell
.\.venv\Scripts\python.exe -m tools.analysis.plot_results --help          # 重绘已有训练与测试图表
.\.venv\Scripts\python.exe -m tools.analysis.analyze_results --help       # 从一次评测导出分析表
.\.venv\Scripts\python.exe -m tools.analysis.compare_evaluations --help   # 对齐并比较两次评测
.\.venv\Scripts\python.exe -m tools.analysis.analyze_parts --help         # 汇总逐物体、逐部件结果
.\.venv\Scripts\python.exe -m tools.viewer.start_p3_viewer --help         # 启动或复用本地查看器
```

## 项目入口与运行

| 入口 | 用途 | 关键参数 |
|---|---|---|
| `train_partseg.py` | train 训练、val 评测并保存最优权重 | `--model`、`--epoch`、`--batch_size`、`--npoint`、`--log_dir`、`--eval_seed` |
| `test_partseg.py` | 加载指定实验的权重，在 test 上评测 | `--log_dir`、`--batch_size`、`--num_point`、`--num_votes`、`--eval_seed` |

### 四专家门控与双分支几何融合

本机已打包正式权重，并用 12,105 件训练物体构建检索库。运行以下命令即可从 ShapeNetPart 原始文件重新推理。使用支持 BF16 的 CUDA 显卡，固定 2,048 点、单次前向和纯 XYZ 输入。复现实验使用种子 42、批大小 8，不加 `--normal`。

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir xyz_fusion --batch_size 8 --num_workers 2 --eval_seed 42 --save_all_predictions
```

模型从 PointNet 初判的低置信度区域选 409 点，每点使用 32 个近邻复判。四专家分支逐点组合初判、复判、六视角深度图的 DINOv2 预测和训练集同类前五件投票。另一分支用 189 维 MLP 裁决，再从前 20 件参考物体中自适应筛选并融合。两路各占一半，合并后做一次镜像校正，再由空间结构网络连续调节小部件概率。独立几何网络提出 32 个八点区域，只接受当前预测已存在的标签。

测试输出位于 `log/part_seg/xyz_fusion/evaluations/<运行编号>/`。打开 `report.html` 查看结果，`metrics.json` 记录小部件 IoU、遗漏和缺失部件误报，`all_predictions/` 保存逐物体预测。使用正式权重复测 2,874 件物体，点准确率 93.9726%，类别平均 IoU 81.9724%，实例平均 IoU 85.5345%，小部件平均 IoU 44.4819%，完全遗漏 218 个小部件，缺失部件误报 106 次。

**重新训练门控**时使用新的输出目录。训练入口固定两条分支的上游模型，重新初始化三个门控，分别用种子 42、7、123 训练 16 轮。训练只读取验证集指定的 930 件校准物体及训练参考库。输出包含完整权重，默认复用基础实验的训练库。训练日志与每轮损失保存在新实验的 `runs/<运行编号>/`。这是最终门控阶段的训练入口，不包含全部上游模型的从零训练。

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg_fusion --fusion_base xyz_fusion --log_dir xyz_fusion_refit --epoch 16 --batch_size 32
.\.venv\Scripts\python.exe test_partseg.py --log_dir xyz_fusion_refit --save_all_predictions
```

**换机或恢复文件**时，复制 `log/part_seg/xyz_fusion/checkpoints/best_model.pth` 和 `bank/`。权重包含 DINOv2 编码器，训练库按需从磁盘读取，两者均由 Git 忽略。已有权重却缺少训练库时只运行第二条命令。第一条仅适用于本机旧实验迁移，需有原 `pointnet_xyz_b` 权重与 `research` 下的各组件权重。打包和建库均拒绝覆盖已有目标。打包后，推理与门控复训均无需 `research` 目录或预先导出的测试预测。

```powershell
.\.venv\Scripts\python.exe -m tools.package_xyz_fusion --log_dir xyz_fusion
.\.venv\Scripts\python.exe -m tools.build_xyz_bank --log_dir xyz_fusion
```

### 法向量路线

以下命令在项目根目录运行。两组实验都要求 `--normal`，固定采样种子 42、每件 2,048 点、单次前向，默认批量 8。两组各自从六通道主干出发。四专家组不读取 40 维裁决结果，也不使用三通道主干、XYZ 参考库或双分支后处理。

| 实验名 | 运行内容 | 实例 mIoU | 小部件平均 IoU |
|---|---|---:|---:|
| `normal_b`，`--b_policy baseline` | 六通道 PointNet | 83.8679% | 39.2944% |
| `normal_b`，`--b_policy legacy` | 局部复判 B 与置信度规则 | 84.0251% | 42.5791% |
| `normal_b`，`--b_policy learned`（默认） | 局部复判 B 与 40 维 MLP | 84.4289% | 43.3055% |
| `normal_fusion`，`--no_mirror` | 四专家直接输出 | 85.0674% | 45.4486% |
| `normal_fusion`（默认开启镜像） | 四专家门控与镜像校正 | 85.1946% | 45.4777% |

表中为本机正式框架的全测试集复测。论文的四专家加镜像存档为 85.2183%，本次低 0.0237 个百分点。项目保留两份记录，详见[复测说明与完整对照](docs/normal_fusion.md)。

**直接测试**

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_b --normal --b_policy baseline --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_b --normal --b_policy legacy --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_b --normal --b_policy learned --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_fusion --normal --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --log_dir normal_fusion --normal --no_mirror
```

加载 `log/part_seg/<实验名>/checkpoints/best_model.pth`，结果写入 `evaluations/<运行编号>/`。打开 `report.html` 查看点云，`metrics.json` 包含小部件指标。四专家评测需要支持 BF16 的 CUDA 设备及本路线的 `bank/`。

**复训裁决器、门控及消融**

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg_b --normal --b_base normal_b --log_dir normal_b_refit
.\.venv\Scripts\python.exe -m tools.evaluate_normal_ablation --review_local --local normal_b
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg_normal_fusion --normal --fusion_base normal_fusion --log_dir normal_fusion_refit --fit_controls
.\.venv\Scripts\python.exe -m tools.evaluate_normal_ablation --log_dir normal_fusion --local normal_b --controls normal_fusion_refit
```

两条训练命令均冻结已训练的上游网络，本机已完成复训，再次训练请更换输出目录。第一条只用训练集拟合 40 维裁决器。第二条在预留的 937 件验证物体上复核三种局部预测方式，改用 `--local normal_b_refit` 可复核新权重。第三条拟合四专家门控，`--fit_controls` 另外训练三专家、仅用检索特征、随机同类检索三组门控。最后一条在同一批测试物体上评测各组，生成 `scores.csv`、`per_shape.csv`、`paired.csv`。将最后一条的 `--log_dir` 改为 `normal_fusion_refit` 可同时比较本机复训的四组门控。

**迁移和恢复**

本机已有独立的 `normal_b`、`normal_fusion` 权重，正式运行不导入研究脚本。换机时复制相应实验的 `checkpoints/`，另复制 `normal_fusion/bank/` 或用第二条命令重建。复训实验默认引用基础实验的库。第一条仅用于从本地历史实验一次性迁移，需有旧六通道裁决包、法向量 B、检索门控以及深度图编码器和视觉分类头。两条命令均保护已有目标。权重、数据与检索库不随 Git 分发。

```powershell
.\.venv\Scripts\python.exe -m tools.package_normal_fusion
.\.venv\Scripts\python.exe -m tools.build_xyz_bank --log_dir normal_fusion
```

### 1. 先运行一轮，检查完整流程

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 1 --batch_size 4 --npoint 2048 --eval_seed 42 --log_dir pointnet_xyz_val_check
```

这会仅使用 train 划分训练，完成一轮训练和独立 val 评测，并将结果保存到 `log/part_seg/pointnet_xyz_val_check/`。一轮结果仅用于确认流程，不代表模型最终性能。

### 2. 正式训练

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 251 --batch_size 4 --npoint 2048 --eval_seed 42 --log_dir pointnet_xyz_val_run01
```

每次独立实验使用新的 `--log_dir`。脚本会尝试加载同名目录中的旧权重，但当前逻辑不支持完整恢复优化器等训练状态。

#### 训练指令参数

命令中的 `train_partseg.py` 是训练入口，后面的 `--参数名 值` 控制本次实验；未填写的参数采用下表默认值。上面的示例将 batch size 改为本机已经验证的 `4`，脚本默认值仍是 `16`。

| 参数 | 默认值 | 含义与使用方式 |
|---|---|---|
| `--model` | `pointnet_part_seg` | 网络结构名称，对应 `models/<名称>.py`；可选的部件分割模型见下表。新模型应使用新的实验目录。 |
| `--epoch` | `251` | 训练循环的目标总轮数，不是额外增加的轮数。新实验用 `--epoch 1` 检查流程；已有权重时的起始轮次见下文。 |
| `--batch_size` | `16` | 每批物体数，同时用于训练和训练中的逐轮 val 评测。每个物体包含 `--npoint` 个点；显存不足时减小。本机已验证 `4`。训练会丢弃最后不足一批的样本。 |
| `--npoint` | `2048` | 每个物体采样的点数，用于训练和逐轮评测；例如 `--npoint 2048`。点数越多通常越占显存。 |
| `--normal` | 关闭 | 加入法向量：输入由 XYZ 三维变为 XYZ＋法向量六维。它是开关，直接写 `--normal`，后面不跟 `True`；不写表示仅用 XYZ。 |
| `--log_dir` | 按当前日期时间生成目录名 | 实验名称，例如 `pointnet_xyz_val_run01`，实际目录为 `log/part_seg/pointnet_xyz_val_run01/`。用于保存日志和权重，也决定是否尝试加载旧权重；填写目录名，不是 `.pth` 文件路径。省略时生成 `YYYY-MM-DD_HH-MM-SS` 名称。 |
| `--eval_seed` | `42` | **训练期间的 val 评测种子。** 例如 `--eval_seed 42` 使每个 val 物体在每轮评测时使用固定的采样点，并固定评测中的模型随机操作。该值保存进权重，供以后测试时读取。train 的点采样、增强和模型初始化仍保持随机。 |
| `--num_workers` | `10` | train/val 的 DataLoader 子进程数；设为 `0` 可关闭多进程，便于 Windows 下排查读取问题。 |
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

- **从头训练：** 使用新的 `--log_dir`，例如将 `pointnet_xyz_val_run01` 改为 `pointnet_xyz_val_run02`。
- **尝试接着训练：** 使用已有实验的 `--log_dir`，并保持 `--model` 和 `--normal` 与原实验一致；脚本会读取其中的 `best_model.pth`。只允许加载同一独立 val 协议、相同划分指纹和相同评测采样设置的权重；加载失败会明确报错，不会悄悄从头训练。旧版 trainval/test 权重必须使用新目录重新训练，以免把看过 val/test 的模型用于独立评测。
- **当前恢复逻辑有限：** 只恢复模型参数和检查点里的 epoch，没有恢复优化器及随机状态，但会沿用检查点的历史 val 最优阈值；从保存的零基 epoch 本身重新循环，会重复该轮。起点是最优权重对应的轮次，可能早于上次训练的最后一轮。`--epoch 200` 表示循环目标上限为 200，不是再训练 200 轮。

例如，已有 `pointnet_xyz_val_run01` 时，下面命令会尝试加载其权重并训练到目标轮数：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 300 --batch_size 4 --npoint 2048 --eval_seed 42 --log_dir pointnet_xyz_val_run01
```

每次 **val Instance mIoU** 达到本次运行的新最优值时，脚本覆盖保存 `best_model.pth`，不会保存每一轮的全部权重。同名目录继续训练时，沿用检查点的 val 最优阈值，达到或超过该值才覆盖权重。每次运行单独留档，CSV 中用 `run_id` 区分；重复的 epoch 不会被连成同一条学习曲线。

### 3. 测试已有权重

先测试上面的一轮检查实验：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_val_check --batch_size 8 --num_point 2048 --num_votes 1
```

测试正式训练结果时，将 `--log_dir` 改为 `pointnet_xyz_val_run01`。测试入口优先从检查点元数据读取模型，旧权重才从实验日志推断；测试点数、法向量选项应与训练保持一致。`--num_votes 1` 表示单次前向评测。

#### 测试指令参数

测试只加载权重进行推理和统计指标，不更新模型参数，也不会继续训练。测试的 batch size 可以与训练不同。

| 参数 | 默认值 | 含义与使用方式 |
|---|---|---|
| `--log_dir` | **必填** | 要测试的实验名称。例如 `pointnet_xyz_val_run01` 会加载 `log/part_seg/pointnet_xyz_val_run01/checkpoints/best_model.pth`；填写实验目录名，不是完整目录或 `.pth` 路径。 |
| `--batch_size` | 融合模型和六通道 PointNet+B 为 `8`，其余为 `24` | 每批测试的物体数。复现融合结果建议保持为 8。 |
| `--num_point` | `2048` | 每个测试物体采样的点数；对应训练的 `--npoint`，建议使用相同值以保持评测设置一致。 |
| `--normal` | 关闭 | 是否使用 XYZ＋法向量，必须与训练权重对应的输入通道一致。训练用了 `--normal`，测试也要加；训练仅用 XYZ，测试也不加。 |
| `--eval_seed` | 默认读取权重中的种子，缺省为 `42` | 测试集的采样种子。普通 PointNet 允许显式覆盖。法向量复判和门控实验固定为 42，融合模型还须与参考库设置一致。 |
| `--num_workers` | `4` | test 的 DataLoader 子进程数，`0` 关闭多进程。 |
| `--vis_samples` | `16` | 测试时导出的真实点云样本数；按类别轮流、文件顺序预先选择，默认每类一个，不按预测好坏挑选。`0` 关闭点云 PNG/NPZ 导出，仍保存指标、类别图和报告。 |
| `--gpu` | `0` | 用于推理的 NVIDIA GPU 编号，本机使用 `--gpu 0`。 |
| `--num_votes` | PointNet+B 和融合模型 `1`，其他模型 `3` | 对同一批采样点执行前向传播并平均分割得分。融合模型和六通道 PointNet+B 仅支持单次推理。 |
| `--b_policy` | PointNet+B 默认 `learned` | 适用于 `pointnet_xyz_b` 和 `normal_b` 等局部复判模型。`baseline` 输出初判，`legacy` 比较最高置信度，`learned` 使用 40 维 MLP。 |
| `--no_mirror` | 关闭 | 仅适用于法向量四专家模型。加上该参数会跳过镜像校正，直接输出门控结果。 |
| `-h` / `--help` | — | 打印参数帮助并退出，不执行评测。 |

测试没有 `--model`、`--epoch`、`--learning_rate` 或 `--optimizer` 参数。新权重记录了模型名称，测试优先读取该名称，再用项目 `models/` 中的结构加载权重；旧权重要求实验 `logs/` 下恰好有一个模型日志，再从其文件名推断模型。请保持模型代码兼容，旧权重还需保留对应日志，并避免在同一实验目录混用不同模型。如果只有一个单独的 `.pth` 文件，当前测试入口不能直接通过参数指定它。

训练与测试参数的对应关系：

| 训练设置 | 测试如何填写 |
|---|---|
| `--log_dir experiment_a` | 使用相同的 `--log_dir experiment_a`，即可找到该次实验的权重。 |
| `--model pointnet_part_seg` | 测试不填写 `--model`，从检查点元数据读取，旧权重回退到日志；结构必须与权重匹配。 |
| `--npoint 2048` | 建议填写 `--num_point 2048`；注意参数名称不同。 |
| `--eval_seed 42` | 推荐省略，自动读取权重中保存的 `42`；显式填写 `--eval_seed 42` 效果相同。 |
| 使用 / 不使用 `--normal` | 测试必须保持相同的法向量开关。 |
| `--batch_size 4` | 测试可以使用 `--batch_size 8`，根据可用显存调整。 |

#### `--eval_seed` 在训练和测试中如何对应

`eval_seed` 是**评测随机种子的编号**，可填写 `0` 到 `4294967295` 的整数；例如 `42`、`7`。每个物体根据自己的 ID 和这个编号生成固定的采样点。点数由训练的 `--npoint`、测试的 `--num_point` 决定，种子数值的大小没有精度高低之分。

训练与测试的取值规则不同：

| 场景 | 实际使用的种子 | 作用 |
|---|---|---|
| 训练时省略 `--eval_seed` | `42` | 固定每轮 val 的评测点，并将 `42` 保存进检查点。 |
| 训练时填写 `--eval_seed 7` | `7` | 固定每轮 val 的评测点，并将 `7` 保存进检查点。 |
| 测试时省略 `--eval_seed`，权重记录了 `7` | `7` | 自动沿用这次训练记录的评测设置。 |
| 测试时填写 `--eval_seed 42`，权重记录了 `7` | `42` | 命令行参数优先，改用另一套测试采样点，并改变评测中的模型随机操作；权重本身不会被修改。 |
| 测试时省略 `--eval_seed`，旧权重没有记录种子 | `42` | 使用默认种子固定测试点；旧权重的历史训练和选模流程仍保持原有性质。 |

例如，下面这次训练明确使用种子 `7`：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --epoch 1 --batch_size 4 --npoint 2048 --eval_seed 7 --log_dir pointnet_xyz_seed7_run01
```

测试该次权重时，**推荐省略 `--eval_seed`，自动读取保存的 `7`**：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_seed7_run01 --batch_size 8 --num_point 2048 --num_votes 1
```

也可以明确写出同一个值，下面的测试命令与上一条使用相同的评测设置：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_xyz_seed7_run01 --batch_size 8 --num_point 2048 --num_votes 1 --eval_seed 7
```

同一实验目录继续训练时，`--eval_seed` 和 `--npoint` 必须与已有权重记录一致，否则训练入口会报错。上例继续训练时仍需填写 `--eval_seed 7`；省略会采用训练默认值 `42`，与原记录冲突。需要更换种子做新实验时，请使用新的 `--log_dir`。

公平比较不同模型或 XYZ/法向量输入时，应保持相同的评测种子和点数。val 与 test 包含不同物体，各自固定自己的点；训练命令中的这个参数只作用于 val 评测。**单独设置 `eval_seed` 无法使整次训练完全可复现**，模型初始化、train 采样、增强等随机过程仍未统一固定。

例如，使用法向量的一组训练与测试命令为：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg --normal --epoch 251 --batch_size 4 --npoint 2048 --eval_seed 42 --log_dir pointnet_normal_run01
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_normal_run01 --normal --batch_size 8 --num_point 2048 --num_votes 1
```

直接测试本机已经生成的一轮检查权重：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_logs_vis_20261022 --batch_size 8 --num_point 2048 --num_votes 1
```

结果会打印到终端并追加到该实验的 `eval.txt`。每次测试还会新建 `evaluations/<eval_id>/`，保存完整指标、逐物体结果、类别图、点云三视图及可旋转的离线 HTML 报告。

## 日志与可视化

训练和测试会自动生成下列文件，数据仍仅从 train/val/test 各自读取：

```text
log/part_seg/<log_dir>/
├── checkpoints/best_model.pth       # 按 val Instance mIoU 选出的权重
├── logs/<model>.txt                # 累计训练文本日志
├── metrics.csv                    # 每轮汇总，含 run_id；可用 Excel 打开
├── metrics.jsonl                  # 每轮完整记录，含各类别 IoU 和物体数
├── figures/                       # 最近一次训练会话的图表
│   ├── learning_curves.png         # loss、准确率、val mIoU、学习率
│   └── val_category_iou.png        # 该会话最后一轮的 val 各类别 IoU
├── runs/<run_id>/
│   ├── config.json                # 本次训练配置、环境、来源、状态、总耗时
│   ├── events.log                 # 本次训练文本日志；失败时含异常
│   ├── sources/                   # 运行时源代码与依赖文件副本
│   ├── history.csv                # 仅本次训练会话的逐轮指标
│   └── figures/                   # 本次会话图表，后续运行不会覆盖
├── eval.txt                       # 累计测试文本日志
└── evaluations/<eval_id>/          # 每次测试独立目录，ID 使用 UTC 时间
    ├── config.json                # 最终生效参数、权重 SHA-256、划分与采样配置
    ├── metrics.json               # 总体及各类别指标，数值为 0～1
    ├── per_category.csv           # 类别名、物体数、平均形状 IoU
    ├── per_shape.csv              # 所有测试物体的 ID、类别、点数、准确率、IoU
    ├── report.html                # 离线交互报告：可旋转/缩放，同步三个视图
    ├── figures/                   # 类别柱状图；真实标签/预测/错误点 PNG
    └── predictions/               # 选定样本的 points、truth、prediction 数组（NPZ）
```

**每轮记录：** train/val 总 loss、分割 NLL、点准确率、val 部件平均准确率、Class/Instance mIoU、学习率、BatchNorm momentum、实际处理的物体/点数、train/val 耗时、绘图前的 epoch 耗时、GPU 张量分配峰值、是否更新最优权重及最优 epoch。训练会丢弃最后不足一批的样本，因此实际训练数可能小于划分总数。

总 loss 包含模型自身的正则项；`nll_loss` 只记录分割 NLL。loss 按实际点数加权汇总。训练准确率按全部 50 类取最大分数，val/test 则限制在已知物体类别的合法部件内，所以两者的准确率定义不同。物体类别来自 DataLoader 返回的类别标签；IoU 计算仍使用真实逐点标签。不存在的部件类别指标保存为 JSON `null`，不伪造数值。

`config.json` 保存 Python/PyTorch/NumPy/Matplotlib/CUDA 版本、GPU、Git 提交及工作区状态、代码 SHA-256、实际采样种子、划分指纹、初始权重信息，以及 `running/completed/failed` 状态。每次训练/测试都有使用 UTC 时间的独立 ID，不会覆盖以前的会话或测试记录。历史文本日志没有的 loss、耗时和逐点预测不会被补造。

**查看图：** 训练后打开 `figures/learning_curves.png`；仅训练一轮时图上只有一个点。测试后打开对应 `evaluations/<eval_id>/report.html`，从下拉框选物体，拖动旋转、滚轮缩放，真实标签/预测/错误点同步显示；灰色是预测正确，红色是错误点。报告完全离线，无需额外网页服务。PNG 可以直接用于汇报，NPZ 保留画图使用的精确数组，HTML 坐标为显示而保留六位小数。

例如，测试并导出每个物体类别的一个真实样本：

```powershell
.\.venv\Scripts\python.exe test_partseg.py --log_dir pointnet_logs_vis_20261022 --batch_size 8 --num_point 2048 --num_votes 1 --vis_samples 16
```

图中的部件名使用数据集的全局标签编号（如 `Part 12`），不猜测其语义名称；真实标签与预测使用同一套颜色、相同点和视角；默认按 Y 轴向上显示，NPZ 仍保存原始 XYZ 顺序。预选样本仅用于展示，不代表总体精度，应结合全部测试物体的 CSV 指标。

只重画已有学习曲线和测试类别柱状图，不重新训练或推理：

```powershell
.\.venv\Scripts\python.exe -m tools.analysis.plot_results --log_dir pointnet_logs_vis_20261022
```

默认选择最后一个有结构化记录的训练会话和最后一个有指标文件的测试记录。可通过 `--run_id <训练ID>`、`--eval_id <测试ID>` 指定历史记录；图表写回各自目录。旧实验若只有文本日志，需要重新运行才能取得原先未记录的指标。

查看全部参数：

```powershell
.\.venv\Scripts\python.exe train_partseg.py --help
.\.venv\Scripts\python.exe test_partseg.py --help
```

## 数据划分与固定评测点

训练入口仅创建 train、val 数据集：train 用于参数更新，val 用于每轮评测并按 **val Instance mIoU** 保存 `best_model.pth`。训练过程不读取 test 点云、不使用 test 指标选模；训练完成后，使用 `test_partseg.py` 对选定权重做最终测试，避免反复根据 test 结果调参。

原始 JSON 的 train/val、train/test、val/test 分别重叠 9、23、3 个物体。DataLoader 保留原始文件，按 **test > val > train** 的优先级确定唯一归属：test 全部保留，val 排除 test 成员，train 排除 val 和 test 成员。匹配键为“类别目录/物体 ID”，不会把不同类别的同名文件混为一谈。

| 划分 | 原始物体数 | 当前有效物体数 | 用途 |
|---|---:|---:|---|
| train | 12,137 | 12,105 | 随机采样、增强、反向传播 |
| val | 1,870 | 1,867 | 固定采样，选最优权重 |
| test | 2,874 | 2,874 | 固定采样，最终独立测试 |

**固定采样方法：** 对每个 val/test 物体，将采样方法版本、`eval_seed` 和“类别目录/物体 ID”拼成字符串，计算 SHA-256；将前 4 字节按小端解释为局部种子，创建 NumPy `RandomState`（MT19937），再按 `npoints` 有放回采样。保持原版有放回采样策略，只固定索引，不按照真实部件标签挑点。

这样无需预先导出另一份数据，相同物体、种子、点数和原始文件会生成完全相同的采样点，与读取顺序、worker 数量、训练随机数及 XYZ/法向量开关无关；评测 RNG 不消耗训练的 NumPy RNG。归一化在载入时完成一次，避免缓存内容被反复修改。

训练仍用随机点和随机增强。val/test 的模型侧随机数也在独立 PyTorch RNG 上下文中固定，控制 PointNet++ 内部 FPS 等随机操作，同时恢复训练 RNG 状态。固定输入点不等于保证跨 GPU/软件版本逐位一致；改变 batch size 或投票次数也可能改变 PointNet++ 内部随机采样轨迹。

采样设置（版本、种子、点数、有放回策略）、有效划分数量及成员指纹会写入日志和新检查点。训练时省略 `--eval_seed` 使用 `42`；测试时省略则优先读取权重保存的种子，仅在权重没有记录时回退到 `42`。可以在训练日志的 `VAL_SAMPLING`、测试日志的 `TEST_SAMPLING` 中查看最终生效的 `seed`。改变点数或种子就是改变评测设置，不应将结果直接作为同一条件下的比较。

回归检查：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## P3 评测与分析交付

已完成两组 PointNet 的2874个测试物体配对评测、mIoU核对、16类与50部件统计，以及三条失败分析主线。结果材料可直接在GitHub浏览，无需运行模型。

- [P3正式评测与分析报告](docs/P3最终评测与分析报告.md)：主要结论、16类表、手算案例与代表图。
- [逐物体配对结果](results/p3_20261029/paired_objects.csv)、[50部件对照表](results/p3_20261029/category_part_comparison.csv)。
- [详细观察与讨论](docs/P3观察与讨论.md)、[后续研究方向](docs/后续研究方向讨论.md)。
- [结果与分析材料索引](results/p3_20261029/README.md)、[指标说明与本地点云查看器](docs/P3评测与分析.md)。

仓库提交结果表、代表图和分析代码；原始数据、模型权重及全量逐点预测缓存不纳入本次提交。GitHub上的报告可独立阅读；本机交互查看器及预测级复算需要相应本地数据与预测文件，具体见使用说明。不需要另下载P3交接压缩包。

P3 新增：测试自动导出部件交并集、混淆矩阵、类别分布与最低分/中位样本。使用和指标手算说明见 [P3 评测与分析](docs/P3评测与分析.md)。

## P2 训练与实验交接

新增统一训练种子、检查点恢复及批次级暂停续训。两组 PointNet 基线均完成 200 轮训练；测试 Instance mIoU：XYZ 82.80%，XYZ＋法向量 83.87%。

- [运行环境与入口](docs/P2_LOCAL.md)
- [训练设置](docs/P2_RUN_PLAN.md)
- [暂停与续训](docs/P2_PAUSE_RESUME.md)
- [实验结果与分析](docs/P2_RESULTS.md)
- [表 10 · 原始法向量与逆转置并单位化对照](results/p2_normal_alignment/)
- [附录 A · 输入点数与采样稳定性（45 组评测）](results/p2_sampling45/) · [复核与复评说明](research/p2_sampling45/)
- [模型结构与损失](docs/P2_MODEL.md)

权重、200 轮指标和完整测试明细通过 `P2_交接包_20261028.zip` 单独共享。数据集和 Python 环境另行准备；本仓库保留代码、结果表和精选图表。

## P4 中期交付

P4 中期交付：已在 RTX 4060 Laptop 上完成两组完整测试，提供五组 GT/预测/错误点对比图、案例说明和 P2 复核记录，入口见 [P4 结果](results/p4_20261030/README.md)与 [P4 报告](docs/P4_RESULTS.md)。两页 PPT 保留在本机、单独共享。本机实际依赖记录见 [P4 环境](results/p4_20261030/environment/README.md)。

## 局部复判的 MLP 接受裁决

纯 XYZ 是默认路线，XYZ＋法向量是使用同一批采样点的对照实验。两条路线各自在局部复判后使用三分类 MLP 决定是否接受新标签，在 2,874 个测试物体上的 Instance mIoU 分别为 **84.198%** 和 **84.429%**(XYZ+法向量)。

[两条路线的 MLP 结构、特征与训练数据](docs/xyz_b_mlp_gate.md) · [整体消融与 16 类配对测评](docs/xyz_b_mlp_evaluation.md)
