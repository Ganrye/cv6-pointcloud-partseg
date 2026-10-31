# P4 案例来源与核对记录

整理日期：2026-10-31；工作分支：nzy。本文件记录实际来源和检查边界。

## 本机评测与原始数组

2026-10-31在本机加载P2交付的两组最佳权重，各自完成2874物体的test复测，导出完整`all_predictions/manifest.csv`及逐物体NPZ。没有重新训练。五例正式图均由本机这两次评测的新NPZ独立绘制；P3原图保留在[../p3_20261029/figures/](../p3_20261029/figures/)，未复制进P4交付，非本次绘图输入。

本次评测摘要、配置、指标及逐物体表已归档到[reproduction/](reproduction/)。完整NPZ留在被Git忽略的`log/`下，文件名由该运行的manifest映射完整物体ID；不能仅凭序号跨运行认定身份。每个选定NPZ的确切相对路径和SHA256见[cases.csv](cases.csv)及[正式绘图manifest](figures/final/render_manifest.json)。

| 项目 | A：XYZ | B：XYZ＋法向量 |
|---|---|---|
| 评测ID | `20261031T112504209332Z_73c853` | `20261031T112643836024Z_0509c8` |
| 原始评测目录 | `log/part_seg/P4_XYZ/evaluations/20261031T112504209332Z_73c853/` | `log/part_seg/P4_normals/evaluations/20261031T112643836024Z_0509c8/` |
| 权重SHA256 | `378e08c3ae9be0f32999d94d9281097c4b911e60e72ce04b7a2bd9e7b5b03604` | `6076c4d388fe9096032a0a728929237119c9b2f960c902548e09d0f3523ee0a5` |
| val选模最佳轮次（从1计） | 133 | 123 |
| 配置/指标归档 | [XYZ/config.json](reproduction/XYZ/config.json)、[metrics.json](reproduction/XYZ/metrics.json) | [XYZ_normals/config.json](reproduction/XYZ_normals/config.json)、[metrics.json](reproduction/XYZ_normals/metrics.json) |

共同协议：`sha256-mt19937-choice-replacement-v1`，eval_seed=42，npoints=2048，replace=True，num_votes=1，batch_size=4，num_workers=0。A仅输入XYZ，B输入XYZ＋法向量；预测标签限制在已知物体类别的合法部件内。权重均按val选出，test未用于选模。test成员指纹均为`49572d3a7521b9ed2160f2a2cb7e2914f49af810425ea3834ba0323b2e7cf244`。

本机环境：Windows，NVIDIA GeForce RTX 4060 Laptop GPU，Python 3.11.9，PyTorch 2.7.1+cu128，CUDA runtime 12.8，NumPy 2.4.6，Matplotlib 3.11.2。绘图在CPU完成。环境检查记录见[environment/](environment/README.md)；实际评测环境以每组config为准。

推断记录的Git提交为`6e4724a360e1ce64c710c98045efc8c85d1b8f6f`，`git_dirty=True`。因此源码身份同时以两组config的逐文件SHA256及[reproduction/summary.json](reproduction/summary.json)记录为准，不能仅用提交号代替。

## 案例选择来源

- C01—C04完整ID沿用P3已发布的`results/p3_20261029/selected_cases.csv`，在本机复测前冻结。`xyz_median`、`largest_drop`、`largest_gain`是当时的选择角色，不是本机重新排行后的结论。P3选样和本机P4分数分别记录，不拼接不同运行的预测与指标。
- C05来自测试脚本推断前按类别、文件顺序固定的16类展示ID，后续按Chair类别取这一例；没有按其分数选择。该设计不是随机抽样，也不能称为全体无偏样本。
- 最终绘图输入为[reproduction/frozen_case_selection.csv](reproduction/frozen_case_selection.csv)。比较脚本另外产生的`reproduction/selected_cases.csv`是本机自动统计结果，不是本次五例绘图的输入清单。

## 从NPZ到图的检查

1. 通过各运行manifest按完整物体ID配对，核对类别，拒绝缺失、重复和越界文件路径。
2. 对A/B的2048点坐标、顺序和GT逐项作完全相等检查；GT及预测均须为该类别的合法整数部件标签。
3. 从数组重算交集、并集、各部件IoU、单物体IoU和点准确率，与本次各运行`per_shape.csv`逐例核对；GT和预测同时缺失的合法部件计IoU=1。
4. 核对错→对、对→错、两组均对、两组均错四种点状态之和为2048，错误点及准确率相互一致。
5. 正式图与PPT版分别记录原始输入哈希、评测文件哈希、绘图源码哈希、输出图哈希和每例参数；10张输出PNG及10份选例NPZ哈希已再次核验。

[reproduction/comparison.json](reproduction/comparison.json)记录了全量2874物体、5885952采样点的A/B坐标及GT对齐，以及本机与P2参考结果的差值。本次batch_size为4，P2为16；本机结果与P2存在微小差异，均保留实际数值，不宣称逐位完全相同。五例指标以本机NPZ重算结果为准。

## 绘图参数与颜色

独立绘图脚本为`tools/plot_p4_cases.py`，仅依赖NumPy和Matplotlib；CPU渲染。脚本SHA256：`bafea6222c28608314d0e63b84f007212f897e07773989a85d049f5d2a434dcf`。

正式图每例为3740×1870、220dpi、17×8.5英寸，五列为GT/A/B/A错误/B错误，两视角为elev=20°与azim=-60°、30°，Y轴向上、正交投影、point_size=4、depthshade=False。同例各面板共享中心、半径和范围，具体值保存在manifest的`drawing`字段。部件颜色按该类别合法Part编号顺序固定为蓝`#2563eb`、橙`#f97316`、绿`#16a34a`、紫`#a855f7`等；同一Part在同例GT/A/B中颜色一致。错误图正确点灰`#cbd5e1`，错误点红`#ef4444`；错误定义为逐点预测标签不等于GT。

PPT紧凑版为同源3740×561、220dpi、17×2.55英寸，仅保留第一视角及必要列标题/图例；完整ID、分数和选择依据由PPT原生文字附上。[正式manifest](figures/final/render_manifest.json)与[PPT版manifest](figures/slides/render_manifest.json)各自记录参数和输出哈希。P3原图保留在[../p3_20261029/figures/](../p3_20261029/figures/)，未复制进P4交付，非本次绘图输入。

## 正式输出图SHA256

| 案例 | 图像 | SHA256 |
|---|---|---|
| C01 | [双视角PNG](figures/final/C01_Chair_comparison.png) | `c0e7566c8b3b3670573c2e06e6758dc2bb5238c29eaa69b0955933bfb8e76747` |
| C02 | [双视角PNG](figures/final/C02_Table_comparison.png) | `14e9a23f9c51982cf691df87e0ae00ffdbf17b6ea7703a9037c66eff0c54a020` |
| C03 | [双视角PNG](figures/final/C03_Lamp_comparison.png) | `0d768436c49ed70763bfdec7d9f1a466422564c2e3941e1721d6bc3d0e8fbb61` |
| C04 | [双视角PNG](figures/final/C04_Rocket_comparison.png) | `4d0113a5026697695c3b92e481fad4bcb3f9753930abed7b78a17f80f4d823ca` |
| C05 | [双视角PNG](figures/final/C05_Chair_comparison.png) | `8a0f26acff048aafe7a471f50e4ee6088bc33eacd65ddd97e219ffbe838fabd5` |

## 实际输入及归档哈希

下表哈希按当前文件字节计算。原始评测配置、指标、逐物体表及manifest与`reproduction/`归档副本逐字节一致；后者用`predictions_manifest.csv`保存原始`all_predictions/manifest.csv`。原始NPZ本身不随结果目录复制。

仓库 `.gitattributes` 保留 P4 结果目录原始字节，并固定绘图脚本为 LF，避免 Git 在拉取时转换换行符而改变上述文件哈希。

| 输入/归档文件 | SHA256 |
|---|---|
| `reproduction/XYZ/config.json` | `3eec4c02079b73039ff3b62168cbe4c4d4735d5a953c874def4a231be884ff2c` |
| `reproduction/XYZ/metrics.json` | `0faae46877c2afde54e8a2e8b1c96b7d3facea85f032eaaa0299995ca27231bb` |
| `reproduction/XYZ/per_shape.csv` | `941cc9f5c35288d0cd6818d14fa6263409fffe25e4b8940e7725e9f9dbae5d35` |
| `reproduction/XYZ/predictions_manifest.csv` | `e8b9e47542febcb22d6e90d105644659763c467a3b82fc6e05de6300bae18c61` |
| `reproduction/XYZ_normals/config.json` | `4933fde93affea5a2d9e7947e9c430e05c33879dd62490579cc5314fdb1ee9a0` |
| `reproduction/XYZ_normals/metrics.json` | `768cb6675868d99c6839bccb5dc39fb174f86a25bdfdd3bbb31c9dc878934687` |
| `reproduction/XYZ_normals/per_shape.csv` | `a99358f1320f18300dcb684d3b444707c19459a4766cd150666085529e00bc91` |
| `reproduction/XYZ_normals/predictions_manifest.csv` | `e8b9e47542febcb22d6e90d105644659763c467a3b82fc6e05de6300bae18c61` |
| `reproduction/frozen_case_selection.csv` | `8913576dcb6964e4b48d585f4bb478a3a96f21be2904109ccdaebc7fced6945c` |
| `reproduction/comparison.json` | `b3eee307293510271d90b38304ca2f0e69e8dbda5bc5e9a07485a0c28d70b53d` |
| `reproduction/summary.json` | `000a7da55f364ef62a46ad6b2819e396b8fb6ccfdb695638dbb0c1a002724b9d` |
| `figures/final/render_manifest.json` | `179db1ffeb847a4f2d5edb9bcd2806a3433756828471a75fdce665693348be79` |
| `figures/final/rendered_cases.csv` | `da08765a0d745cc6b2ae8dbb0051daf0d7774ff69a26d62757f542f829d8fc45` |
| `figures/slides/render_manifest.json` | `9c7584161026f8b9922642ad9b470d0ed5e6859104fcd061945754b2742f6eeb` |
| `../p3_20261029/selected_cases.csv`（仅提供C01—C04选样身份） | `702dadc24a58d3abb3bdd3b212a09dec48f7e034de1fad9faac4e66e067da3ca` |

## 完成状态与边界

本次已完成第二台电脑的两组完整test复现、全量逐点对齐及指标重算、五例独立双视角绘图、同源PPT图、案例说明和输入/输出哈希核验。C01/C04/C05已逐图查看；C02/C03由同次制作中的主流程逐图查看，五例均保留完整部件统计，不补充未经证实的语义。

这些记录证明技术核验已执行，不等于队友已人工签字确认，也不能替代课程中的相互复核。群消息发送、Git提交与推送状态不由此来源文件代为证明。
