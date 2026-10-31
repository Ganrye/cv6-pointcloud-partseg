# P4 中期结果：可视化、案例与第二台电脑复测

负责人：nzy。完成日期：2026-10-31。范围：中期 A（XYZ）和 B（XYZ＋法向量），使用 P2 本组训练得到的验证最优权重，完成第二台电脑完整测试、同点对比图、案例说明与 P2 交付复核。本部分没有重新训练网络。

## 1. 已完成的交付

- 两组各 2,874 个测试物体，每物体固定采样 2,048 点；导出全部预测 NPZ，并逐点核对 A/B 坐标和真实标签。
- 五组本机预测图，每组包括 GT、A 预测、B 预测、A 错误点、B 错误点，提供两个固定视角；另有适合汇报的单视角版本。
- 五个案例的身份、选样依据、物体 IoU、错误点变化和逐部件证据，见[案例说明](../results/p4_20261030/cases.md)。
- 六项 P2/P4 总体指标对照、32 行类别对照、5,748 行逐物体对照及全部 A/B 配对结果。
- 两页汇报 [PPT](../results/p4_20261030/P4_midterm.pptx)，以及对队友交付的[复核记录](P4_REVIEW_P2.md)。

完整交付入口：[P4 结果目录](../results/p4_20261030/README.md)。另一位同学对本交付的人工审阅仍需由组内完成。

## 2. 复测方法与可追溯记录

模型为小组使用的 `pointnet_part_seg`。A 输入 XYZ 与物体类别，B 增加数据中的三维法向量；预测只在输入物体类别的合法部件内取最大值。两组使用各自的 val 最优 best，选模轮次分别为第 133、123 轮。

| 项目 | 本机 P4 | P2 原测 |
|---|---|---|
| GPU | RTX 4060 Laptop，8 GB | RTX 5070 Ti Laptop |
| Python | 3.11.9 | 3.11.17 |
| PyTorch | 2.7.1+cu128 | 2.7.1+cu128 |
| NumPy / Matplotlib | 2.4.6 / 3.11.2 | 2.4.6 / 3.11.2 |
| 测试 batch | 4 | 16 |
| 测试物体 / 每物体采样点 | 2,874 / 2,048 | 相同 |
| eval seed / votes | 42 / 1 | 相同 |
| 采样 | 按物体 ID 派生随机状态，有放回采样 | 相同 |

使用 `test-val-train-priority-v1` 排除内置列表的重叠，实际 train/val/test 数为 12,105 / 1,867 / 2,874。划分指纹与检查点元数据相符；test 指纹为 `49572d3a7521b9ed2160f2a2cb7e2914f49af810425ea3834ba0323b2e7cf244`。原始文件按 XYZ、法向量、标签共七列读取；16 类各一份事前选定文件完成有限值、标签和采样核验，随后完整测试实际读取全部测试物体。

原数据下载地址连接超时，最终从同一公开仓库路径的 HF-Mirror 下载；压缩包 CRC 检查通过，本地 SHA256 已记录，但未独立取得发布方校验值，不能仅凭文件名声称已核对发布方原始字节。见[数据来源](../results/p4_20261030/environment/dataset_download.json)和[数据核验](../results/p4_20261030/environment/dataset_check.json)。

| 实验 | 本机 eval_id | best SHA256 |
|---|---|---|
| A | `20261031T112504209332Z_73c853` | `378e08c3ae9be0f32999d94d9281097c4b911e60e72ce04b7a2bd9e7b5b03604` |
| B | `20261031T112643836024Z_0509c8` | `6076c4d388fe9096032a0a728929237119c9b2f960c902548e09d0f3523ee0a5` |

两份 best 的哈希与 P2 交接包一致，完整加载与测试均成功。测试代码基于提交 `6e4724a360e1ce64c710c98045efc8c85d1b8f6f`，运行时工作区含未提交的 P4 文件，因此记录为 `git_dirty=true`；实际参与评测的源码哈希、环境与参数保存在 [A 配置](../results/p4_20261030/reproduction/XYZ/config.json)和 [B 配置](../results/p4_20261030/reproduction/XYZ_normals/config.json)，并非仅以提交号代替全部运行来源。

## 3. 与 P2 原测结果比较

下表分数单位为 %；差值单位为百分点（P4−P2），不是相对百分比。

| 输入 | 指标 | P2 | P4 本机 | 差值（百分点） |
|---|---|---:|---:|---:|
| XYZ | 点准确率 | 93.021010 | 93.021537 | +0.000527 |
| XYZ | Class mIoU | 77.579704 | 77.582980 | +0.003276 |
| XYZ | Instance mIoU | 82.801485 | 82.802396 | +0.000911 |
| XYZ＋法向量 | 点准确率 | 93.558765 | 93.558884 | +0.000119 |
| XYZ＋法向量 | Class mIoU | 79.674821 | 79.673376 | −0.001445 |
| XYZ＋法向量 | Instance mIoU | 83.867775 | 83.868274 | +0.000499 |

六项总体指标最大绝对差为 **0.00327564 个百分点**，说明本机完整测试与 P2 原测结果接近，同时存在实际数值差异。逐物体 IoU 最大绝对差分别为 A 的 **0.6065963**、B 的 **1.4178304** 个百分点，不能把总体接近写成每个物体预测完全一致。GPU、batch 与 Python 补丁版本不同；目前没有通过逐项控制实验确定各差异的具体成因，也不自行设定课程验收容差。

精确数值见[总体对照 CSV](../results/p4_20261030/reproduction/metrics_comparison.csv)、[16 类与 P2 对照](../results/p4_20261030/reproduction/per_category_reference_differences.csv)、[逐物体与 P2 对照](../results/p4_20261030/reproduction/per_object_reference_differences.csv)。P2 原测明细随各实验的 `reference_p2/` 子目录保留。

本机 B 相比 A：点准确率提高约 **0.53735** 个百分点，Class mIoU 提高 **2.09040** 个百分点，Instance mIoU 提高 **1.06588** 个百分点。该结论限定于这两份权重、单个训练种子和当前干净测试协议；没有做多种子统计显著性验证。类别平均 IoU 也有退步，如 Table 约 −0.22805、Motorbike 约 −0.11055 个百分点。

指标含义：点准确率按全部采样点汇总；物体 IoU 先对该类别合法部件的 IoU 平均；Instance mIoU 再对物体平均，Class mIoU 则先在类别内平均、再对 16 类等权平均。合法部件在 GT 和预测中均缺失时按 IoU=1，GT 没有但预测有则为 0。因此点准确率高，并不保证每个小部件都分得好。

## 4. 同点对比与案例结论

全部 2,874 对预测通过物体 ID 配对，A/B 的坐标和 GT 数组完全一致，由原始预测重新计算的逐物体及汇总指标与评测表相符。共比较 5,885,952 个采样位置；有放回采样可能含重复原始点，该数不是不同几何点的数量。

| A→B 状态 | 采样位置数 |
|---|---:|
| 错→对 | 139,511 |
| 对→错 | 107,883 |
| 两组都对 | 5,367,320 |
| 两组都错 | 271,238 |

净增加正确点 31,628；按物体 IoU 比较，1,739 个改善、1,104 个退步、31 个持平。这里按逐物体分数直接比较，没有引入“显著改善”的统计阈值；两组都错也不表示预测成同一个错误部件。

| 案例 | 类别 | A 物体 IoU | B 物体 IoU | B−A（百分点） | 作用 |
|---|---|---:|---:|---:|---|
| C01 | Chair | 93.0823% | 94.2653% | +1.1830 | 分割较好的对照 |
| C02 | Table | 93.9621% | 28.6960% | −65.2661 | 保留明显退步 |
| C03 | Lamp | 6.5630% | 74.4956% | +67.9326 | 展示明显改善及残余错误 |
| C04 | Rocket | 48.5873% | 65.6955% | +17.1082 | 高点准确率仍漏掉小部件 |
| C05 | Chair | 94.6185% | 93.9537% | −0.6649 | 事前文件顺序预选展示 |

C01–C04 的 ID 沿用 P3 已有诊断选例，在本机预测前冻结；没有按 P4 分数再次挑选最优或最差，图中数值来自 P4 新预测。C05 来自测试脚本按类别和文件顺序在推理前确定的展示名单，再按 Chair 类别选入汇报；不是随机抽样，也不能作为总体无偏代表。五例均不能替代全量统计。

正式图使用相同采样点、正交投影、视角（仰角 20°，方位角 −60°/30°）、坐标范围、点大小和部件配色；红色表示预测与 GT 不同，灰色表示正确。数字 Part 是数据标签编号，不给未经核实的编号附加语义部件名称。选样依据、源 NPZ 哈希、图片哈希和全部绘图设置见[绘图 manifest](../results/p4_20261030/figures/final/render_manifest.json)。

- **Lamp C03：**错误采样点从 1,896 降到 193，大块区域与 GT 的标签对应明显改善；仍有细长结构被误分，不能表述为完美分割。
- **Table C02：**错误点从 95 增至 1,324，B 未预测出 GT 中出现的 Part 49，并预测出 GT 中没有的 Part 48。这里能确认标签混淆，尚不能仅凭图认定法向量质量是原因。
- **Rocket C04：**B 点准确率约 98.93%，但 15 个 GT Part 42 采样点在 A/B 中均未被预测为该部件，说明小部件会被整体准确率掩盖。
- **Chair C05：**A/B 总体分区接近，错误点由 73 增至 87；展示温和退步，补充事后诊断案例。

逐部件交并集及完整身份请以[案例记录](../results/p4_20261030/cases.md)为准。针对法向量噪声/缺失的因果验证属于期末候选，本次没有添加该实验。

## 5. 运行与绘图证据

以下是本次实际运行的命令形式，均从项目根目录执行；A/B 使用独立日志目录。完整数据、环境与权重已存在于本机，未提交到代码仓库。

```powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='8'
.venv\Scripts\python.exe test_partseg.py --log_dir P4_XYZ --batch_size 4 --num_point 2048 --eval_seed 42 --num_votes 1 --num_workers 0 --vis_samples 16 --save_all_predictions
.venv\Scripts\python.exe test_partseg.py --log_dir P4_normals --normal --batch_size 4 --num_point 2048 --eval_seed 42 --num_votes 1 --num_workers 0 --vis_samples 16 --save_all_predictions
```

原始输出分别在 `log/part_seg/P4_XYZ/evaluations/<A eval_id>/` 与 `log/part_seg/P4_normals/evaluations/<B eval_id>/`。`all_predictions/` 保存全量 NPZ；`report.html` 可查看本机原始导出。可提交的轻量配置、指标和预测索引原样复制到 `results/p4_20261030/reproduction/XYZ/` 与 `XYZ_normals/`。

```powershell
$a='log/part_seg/P4_XYZ/evaluations/20261031T112504209332Z_73c853'
$b='log/part_seg/P4_normals/evaluations/20261031T112643836024Z_0509c8'
.venv\Scripts\python.exe compare_evaluations.py --xyz $a --normals $b --output results/p4_20261030/reproduction --reference_xyz log/part_seg/P4_XYZ/reference_p2 --reference_normals log/part_seg/P4_normals/reference_p2 --no_figures
.venv\Scripts\python.exe tools/plot_p4_cases.py --xyz $a --normals $b --cases results/p4_20261030/reproduction/frozen_case_selection.csv --output results/p4_20261030/figures/final
```

绘图工具默认拒绝覆盖已有目录，重画时另选输出目录。汇报图使用同一脚本，加 `--single-view --compact`。图由 Matplotlib 对实际数组绘制，未使用生成式图像工具。

工具的 13 项针对性测试通过，覆盖实际临时图生成、同点/GT错配、非法标签、元数据不一致及自定义选样依据；随后完整真实 A/B 配对和五例实际绘图校验均通过。自动核验不能替代队友对报告解读的人工审阅。

测试入口记录耗时 A 40.67 秒、B 39.81 秒；其中包含数据读取、缓存和导出等工作，没有采用独立预热/同步测速协议，不能用它比较纯 GPU 前向速度。

## 6. 复用与本部分贡献

复用 P1 的数据与训练/测试流程、P2 的两份本组训练权重和交接指标、P3 的完整预测导出/比较工具和四个诊断 ID。P4 新完成第二机环境与完整复测、两组全部预测的配对复核、独立五联双视角绘图工具、五例本机绘图与文字、结果归档、P2 复核和两页汇报。没有把队友原始参考图记为本部分新画图。

提交采用 `nzy` 分支与 PR；根据组内约定，另一位成员审阅后再合并。权重、数据、全量原始日志/NPZ 与本机虚拟环境保留在被忽略的本地路径；需要共享大文件时使用小组约定的 Release 或附件渠道，不加入 Git 历史。本机来源及文件核查详见[sources.md](../results/p4_20261030/sources.md)。
