# P4 对 P2 实验与模型交付的复核记录

复核人：nzy（P4）。日期：2026-10-31。

复核对象为群内分享的 `P2_training&testing.zip`（包内根目录 `P2_交接包_20261028/`），以及交接版本 `1b69e148cfcf585eef52625a16d7c135ac2e35bb` 对应的模型、训练与数据流程说明。本机当前代码为 `6e4724a360e1ce64c710c98045efc8c85d1b8f6f`；核对两版本之间的相关模型、训练状态和 dataloader 文件未发生变化。

## 复核结论与范围

包内四份权重的文件哈希、两组连续 200 轮日志、验证最优轮次、测试配置及逐物体/逐类别指标汇总均核对一致。模型结构与损失的本地文字说明与代码实现一致。

存在一项需要持续披露的交接差异：仓库旧 `requirements.txt` 与 P2 实际运行环境不一致，不能把该旧文件称为本次 P2 的精确环境。两组各只有一个训练种子，当前结果不支持统计显著性或跨种子稳定收益的结论。

复核分为两部分：第 1–5 节的**归档完整性、记录一致性和静态源码核查**，以及第 6 节已完成的第二台电脑完整权重测试。归档核验阶段未反序列化 `.pth`；其后本机复测实际加载了两份 best，导出全量 NPZ 并完成配对、指标重算核验。没有重跑训练或验证批次级续训。总体结果与 P2 接近，但不宣称逐点逐位复现，也不自行设定跨设备验收阈值。

## 1. 交接包和权重完整性

- 压缩包大小：193,026,737 字节；包含 50 个文件记录。
- 压缩包 SHA256：`1e519750f2de0ce22ffd4124882baca7192f8b1f2988066bcee441fa4a713e18`。
- 包含两组 best/last、训练和测试配置、训练指标、完整测试明细、结果图与实验说明。
- 包内不含数据集、NPZ、运行源码或完整环境。这些缺项已在交接说明中提示或可由文件清单确认；本包不能单独承担全量预测浏览，需另备数据/环境并从权重导出预测。

以流式读取包内文件计算 SHA256，四份权重均与包内 README 所列值一致；这个哈希核验步骤没有调用 `torch.load`，实际 best 加载属于第 6 节的后续复测。

| 组别 | 文件 | 实测 SHA256 | 与包内记录 |
|---|---|---|---|
| XYZ | best_model.pth | `378e08c3ae9be0f32999d94d9281097c4b911e60e72ce04b7a2bd9e7b5b03604` | 一致 |
| XYZ | last_model.pth | `6d6504b1ff771c68348d438716df911c7d1862b5ad22aac2b0f9941e77134dae` | 一致 |
| XYZ＋法向量 | best_model.pth | `6076c4d388fe9096032a0a728929237119c9b2f960c902548e09d0f3523ee0a5` | 一致 |
| XYZ＋法向量 | last_model.pth | `dd29315c3882d890e32747e8b768c90da18c54b2c5138c3f8fd5de54a915be2c` | 一致 |

包内各组 `测试明细/测试配置.json`、`metrics.json` 中的 checkpoint SHA256 均指向本组 best，而不是 last。文件哈希一致证明传输后的文件身份一致，不等于已验证其内部训练状态。

## 2. 训练日志、配置和选模记录

检查包内 `训练记录与权重/<组别>/训练指标.csv`、`训练配置.json`：

| 检查项 | XYZ | XYZ＋法向量 |
|---|---|---|
| epoch 行序列 | 严格为 1–200，各一次 | 严格为 1–200，各一次 |
| 训练日志会话数 | 4 个 run_id | 4 个 run_id |
| 训练种子 / eval_seed | 42 / 42 | 42 / 42 |
| normal 开关 | false | true |
| 模型 / 点数 / batch | PointNet / 2048 / 16 | PointNet / 2048 / 16 |
| 每轮实际训练物体数 | 12,096 | 12,096 |
| 每轮验证物体数 | 1,867 | 1,867 |
| 日志中首个验证最大值轮次 | 133 | 123 |
| 对应 val Instance mIoU | 0.8552527323564596 | 0.8621864334934891 |
| 与训练配置 best_epoch / best 分数 | 一致 | 一致 |

逐行核对了累计 `best_epoch`、`best_val_instance_miou` 以及 `is_best`：标记与“严格大于此前最优时更新”的规则一致，平分时未错误更换最佳轮次。学习率与 `max(0.001 × 0.5 ** ((epoch−1)//20), 1e−5)` 一致；检查到的数值字段无 NaN/Inf，训练与验证总 loss 均不低于对应 NLL。

每组跨四个训练会话，合并日志的轮次完整，不存在重复或遗漏轮次。这个检查不独立证明跨会话优化器与随机状态恢复正确；该项需要专门的运行测试，未在本次静态复核中执行。

配置中两组均为 `selection_split=val`、`split_policy=test-val-train-priority-v1`，且 train/val/test 成员指纹一致。[训练入口](../train_partseg.py)实际构造 train 与 val 数据集，用 val Instance mIoU 选 best；[数据加载器](../data_utils/ShapeNetDataLoader.py)按 test 优先、再 val、最后 train 处理重叠，验证/测试按物体 ID 与种子固定有放回采样。

以上核对的是**配置与当前源码规则**，不是对 P2 原始机器每次运行行为的追溯证明。后续第二台电脑完整测试已通过加载器的划分指纹检查，三种有效划分指纹与 P2 配置一致，见第 6 节的实际测试配置。

## 3. 完整测试指标的独立汇总

读取包内两组 `测试明细/per_shape.csv`、`per_category.csv`、`metrics.json` 后复算：

- 每组 2,874 个唯一物体 ID，覆盖 16 类；每个物体记录 2,048 点，共 5,885,952 个采样点。
- Instance mIoU：全部物体 IoU 的等权平均。
- Class mIoU：先各类别内部平均物体 IoU，再对 16 类平均。
- 点准确率：按每物体实际点数加权。
- 每类物体数与类别平均 IoU 均与 per_category 记录逐项一致。

| 组别 | 点准确率（复算） | Class mIoU（复算） | Instance mIoU（复算） | 三项与 metrics 最大绝对差 |
|---|---:|---:|---:|---:|
| XYZ | 93.021010% | 77.579704% | 82.801485% | 1.11 × 10⁻¹⁶ |
| XYZ＋法向量 | 93.558765% | 79.674821% | 83.867775% | 0 |

此处使用 1e−12 作为 CSV 浮点汇总比较的数值容差，**它不是跨硬件复现的允许差异标准**。结果与仓库内 [P2 总体表](../results/p2_20261028/overall_results.csv)、[16 类表](../results/p2_20261028/category_results.csv)的口径一致；百分比表格仅作显示，精确值以 CSV/JSON 为准。

两组测试配置均为 2048 点、eval_seed=42、num_votes=1、num_workers=0、batch=16，normal 开关与各组输入一致。metadata 的 `independent_protocol=true`、checkpoint_epoch=133/123 与交接说明一致。

包内没有逐点 NPZ，因此上述包内汇总检查本身不能独立验证“P2 原始预测数组是否产生这些 IoU”或 A/B 坐标与 GT 是否逐点相同。P4 已在后续本机测试重新导出全量数组，对本机预测完成坐标/GT配对及指标重算，见第 6 节；两类证据不混同。

## 4. 模型和损失说明与代码的一致性

对照 [P2 模型说明](P2_MODEL.md)、[PointNet 部件分割实现](../models/pointnet_part_seg.py)、[T-Net 与正则项](../models/pointnet_utils.py)和[训练/评测循环](../partseg_engine.py)，确认：

- A 输入为 3 通道，B 为 6 通道；已知物体类别以 16 维 one-hot 融合。
- 输入 T-Net 接收全部输入通道、产生 3×3 矩阵；代码只用该矩阵变换 XYZ，再拼回其余特征。
- 特征 T-Net 为 128×128；逐点 out1–out5 与 2048 维全局特征、16 维类别向量拼接，维度合计 4944。
- 拼接保留特征变换前 out3；变换后的特征用于后续 out4/out5，与说明相符。
- 输出为每点 50 标签的 log-softmax；训练使用 `F.nll_loss`，默认平均，配合 log-softmax 等价于对原始分类分数做交叉熵。
- 总损失为分割 NLL 加 0.001 倍特征变换正则；正则计算 `mean(||AAᵀ−I||F)`，没有平方，作用于 128×128 特征矩阵。
- 训练准确率在全部 50 标签上 argmax；验证/测试按已知物体类别限制合法部件。两类准确率曲线口径不完全相同，交付文字已披露。
- 指标代码对 GT 与预测均缺失的合法部件按 IoU=1 处理；Class mIoU 不是把 50 个部件直接平均。

本次只确认本地说明与本地实现，不重新审核论文或所有上游实现，也没有把现有法向量输入能力计为新增模型设计。

## 5. 发现、保留意见与适用边界

### 环境清单不一致

[P2 实跑环境记录](P2_LOCAL.md)为 Python 3.11.17、torch 2.7.1+cu128、NumPy 2.4.6、Matplotlib 3.11.2、tqdm 4.70.1；[旧 requirements.txt](../requirements.txt)仍固定 torch 2.5.1+cu121、NumPy 1.23.5、Matplotlib 3.8.4、tqdm 4.67.1。建议在交付说明中明确各文件用途，不能让接收者把旧文件误认为本次运行冻结环境。本次复核没有修改这些文件。

P4 当前环境已单独记录于 [环境核验](../results/p4_20261030/environment/README.md)：主要依赖匹配 P2，Python 补丁版本为 3.11.9，GPU 为 RTX 4060 Laptop，与 P2 的 Python 3.11.17 / RTX 5070 Ti Laptop 不同。环境随机前向和 CUDA 检查不是完整权重测试成绩；其后的正式权重复测单独记录于第 6 节。

### 实验范围

两组各一个训练种子 42，且输入通道不同；不能据此声称不同模型具有相同初始参数，或小幅差异具有统计显著性。P2 的实验说明已限定为本轮基线对照，未宣称模型结构原创。

包中提供原始权重与日志，而不含数据集和 NPZ。P4 已另行准备数据，用两份 best 完整复测并生成自己的预测；P2 原始 NPZ 仍不在此交接包内。last 的内部 `next_epoch`、优化器/RNG完整性和实际续训行为不在本次复核范围内。

## 6. 第二台电脑完整复测（已完成）

2026-10-31，使用本机 RTX 4060 Laptop GPU 实际加载 P2 两组 best，对完整 2,874 个物体各取 2,048 点重新测试。两次配置均记录为 `status=completed`、`legacy_checkpoint=false`、`independent_protocol=true`，best 的 SHA256 与 P2 原测相同。

实际设置为 batch=4、num_point=2048、eval_seed=42、num_votes=1、num_workers=0、vis_samples=16，并开启全量预测导出。P2 原测 batch=16；本机 batch 和 GPU、Python 补丁版本与其不同，差异已保留。两次使用相同采样协议及成员指纹，torch 线程数为 8。实际代码版本为 `6e4724a`，工作区 `git_dirty=true`，逐文件源码哈希记录于各自 config，不能仅以提交号代替运行源码身份。

### 运行身份和命令

| 组别 | 本机实验 | eval_id | 完整指标 / 配置 |
|---|---|---|---|
| XYZ | P4_XYZ | `20261031T112504209332Z_73c853` | [metrics](../log/part_seg/P4_XYZ/evaluations/20261031T112504209332Z_73c853/metrics.json) / [config](../log/part_seg/P4_XYZ/evaluations/20261031T112504209332Z_73c853/config.json) |
| XYZ＋法向量 | P4_normals | `20261031T112643836024Z_0509c8` | [metrics](../log/part_seg/P4_normals/evaluations/20261031T112643836024Z_0509c8/metrics.json) / [config](../log/part_seg/P4_normals/evaluations/20261031T112643836024Z_0509c8/config.json) |

执行的测试参数如下，均为加载 best 推理，没有追加训练：

```cmd
.venv\Scripts\python.exe test_partseg.py --log_dir P4_XYZ --batch_size 4 --num_point 2048 --eval_seed 42 --num_votes 1 --num_workers 0 --vis_samples 16 --save_all_predictions
.venv\Scripts\python.exe test_partseg.py --log_dir P4_normals --normal --batch_size 4 --num_point 2048 --eval_seed 42 --num_votes 1 --num_workers 0 --vis_samples 16 --save_all_predictions
```

P2 对照记录保存在各实验的 `reference_p2/`，分别为 [XYZ 原测指标](../log/part_seg/P4_XYZ/reference_p2/metrics.json)和[法向量原测指标](../log/part_seg/P4_normals/reference_p2/metrics.json)。完整日志与 NPZ 在被 Git 忽略的 log 目录，本地路径用于核查；公开汇总见 [P4 配对复测记录](../results/p4_20261030/reproduction/comparison.json)。

### 总体差异

差值由未四舍五入的 0–1 原始数值计算后乘 100，单位为百分点。

| 组别 | 指标 | P2 原测 | P4 本机复测 | P4−P2 / 百分点 |
|---|---|---:|---:|---:|
| XYZ | 点准确率 | 93.021010% | 93.021537% | +0.00052668 |
| XYZ | Class mIoU | 77.579704% | 77.582980% | +0.00327564 |
| XYZ | Instance mIoU | 82.801485% | 82.802396% | +0.00091094 |
| XYZ＋法向量 | 点准确率 | 93.558765% | 93.558884% | +0.00011893 |
| XYZ＋法向量 | Class mIoU | 79.674821% | 79.673376% | −0.00144529 |
| XYZ＋法向量 | Instance mIoU | 83.867775% | 83.868274% | +0.00049911 |

六项总体指标中最大绝对差为 **0.00327564 个百分点**。总体接近不等于逐物体逐位一致：相对 P2，XYZ 单物体 IoU 的最大绝对差为 **0.6065963 个百分点**，法向量组为 **1.4178304 个百分点**；逐物体准确率最大差分别为 0.244140625、0.1953125 个百分点。这些是实测差异，不解释为方法新增收益，也没有自行规定一个阈值将其包装为“完全复现”。

### 本机全量预测核验与边界

- 两组均生成 2,874 条 `all_predictions/manifest.csv` 记录及对应 NPZ；这批数组由本机正式推理产生，不是 P3 参考图片反推的数据。
- 配对工具记录 `exact_points_and_gt_alignment=true`：按完整物体 ID 检查 A/B 的坐标与 GT 精确一致，并从数组重新计算逐物体准确率、合法部件平均 IoU，与本机 per_shape 一致。
- 全部 5,885,952 个采样点的四种状态为：错→对 139,511，对→错 107,883，两组都对 5,367,320，两组都错 271,238。四者之和与总点数一致；净增加正确点 31,628，与总点准确率差一致。
- 本机有 1,739 个物体 IoU 提高、1,104 个下降、31 个持平。两组属于独立训练模型，这不是对 A 执行二次纠错。
- 本节完成第二台电脑的完整测试及本机预测一致性核验；没有验证 last 的恢复行为、重训稳定性或逐位跨硬件确定性。P2 原始预测数组未提供，跨运行逐物体差异对照依据其已保存 CSV，不声称已逐点比较 P2 原数组。
