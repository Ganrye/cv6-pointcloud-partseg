# P2 · PointNet 表面法向量对照

本页对应报告表 10。后续[附录 A 采样对照](../p2_sampling45/)使用同一批权重重新导出预测，另行统计了 XYZ 小部件 IoU，原表留空项保持原样。

在同一批 ShapeNetPart 测试物体上，加入原始法向量后，PointNet 初判的 Instance mIoU 提高了 **1.0663 个百分点**。进一步对法向量做逆转置变换并单位化，Instance mIoU 只增加了 **0.0565 个百分点**，Class mIoU 下降了 **0.7182 个百分点**。本次结果不足以支持用新方案替换原六通道基线。

## 三组独立训练

| 输入与处理 | 最佳轮次 | 验证 Instance mIoU | 测试点准确率 | 测试 Class mIoU | 测试 Instance mIoU | 测试小部件 IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XYZ | 133 | 85.5253% | 93.0210% | 77.5797% | 82.8015% | — |
| XYZ + 原始法向量（normal） | 123 | 86.2186% | 93.5588% | 79.6748% | 83.8678% | 39.3068% |
| XYZ + 逆转置并单位化的法向量（invT） | 198 | 86.2197% | 93.6714% | 78.9566% | 83.9243% | 39.6607% |

以上仅含 PointNet 初判。前两组沿用 [P2 原始评测](../p2_20261028/overall_results.csv)。两组六通道模型使用同一批采样点配对复测，原六通道模型的逐物体 IoU 与存档一致。小部件指真实点数为 1 至 102 的部件，按 681 个部件实例等权平均。原 XYZ 存档缺少对应明细，因此该格留空。下游复判与融合实验请使用各自同批次的初判结果。

### 对齐方式

两组六通道模型的输入 T-Net 均读取坐标和法向量，预测 3×3 矩阵 $T$。按行向量约定，坐标变为 $xT$。原实现将原法向量 $n$ 直接拼回。若希望变换后的法向量仍垂直于变换后的切向量 $tT$，可利用 $(tT)(nT^{-T})^T=tn^T=0$，再将 $nT^{-T}$ 单位化。

[模型补丁](model_change.patch) 基于 P2 的 `1b69e14`，用带行列式符号修正的余子式矩阵计算这一方向。矩阵接近奇异时回退到原法向量的单位向量，本次训练、验证及测试均未触发。**逆转置和单位化同时引入**，两者的独立作用尚未分离。特征变换正则只作用于 128×128 特征变换矩阵。

### 训练与评测

- 训练、验证、测试各有 12,105、1,867、2,874 个物体。每个物体有放回采样 2,048 点。验证和测试按物体标识和种子 42 固定采样，已知物体类别，限定合法部件，单次预测。
- 每组从头训练 200 轮，种子 42，批大小 16，Adam，权重衰减 0.0001。学习率从 0.001 开始，每 20 轮减半，最低 0.00001。采用逐点负对数似然和权重为 0.001 的特征变换正则，按验证集 Instance mIoU 选模。
- [固定权重诊断](diagnostics/validation.json) 仅在验证集上进行。固定原六通道权重，推理时直接切换到逆转置并单位化，Instance mIoU 从 86.219% 降至 76.921%。这说明原模型对输入处理方式敏感。上表比较的是各自完成训练的模型。

## 配对分析

| 对照（后者减前者） | Instance mIoU | Class mIoU | 小部件 IoU |
| --- | ---: | ---: | ---: |
| XYZ → normal | +1.0663 [ +0.7888, +1.3600 ] | +2.0951 [ +1.2246, +2.9157 ] | — |
| normal → invT | +0.0565 [ −0.2139, +0.3398 ] | −0.7182 [ −1.3873, −0.0325 ] | +0.3539 [ −0.8196, +1.5130 ] |

差值以未舍入数据计算，单位为百分点。方括号内为 95% 配对自助法百分位区间。按 16 个类别分层，在类内有放回抽取与原类等量的物体，各组共享抽样索引，小部件随所属物体一起抽取。重复 3,000 次，随机种子 42。每组仅训练一个种子，区间仅反映固定权重下的物体抽样波动，未覆盖训练随机性或校正多重比较。

invT 相对 normal 改对 94,183 个点，改错 87,553 个点，净增 6,630 个正确点。耳机、帽子和包袋三类共 39 个物体，仅占测试物体的 1.36%，在 Class mIoU 中合占 18.75%。它们对 Instance 和 Class mIoU 变化的合计贡献分别为 −0.055 和 −0.780 个百分点，解释了两种平均方式下的部分差异。

## 复算

在仓库根目录运行 `python results/p2_normal_alignment/verify.py`。仅依赖 Python 和 NumPy，读取已保存的分数和计数，无需权重、数据集或 GPU。脚本核对选模轮次、验证诊断、测试主表、类别贡献及配对区间。原始推理和训练不在复算范围内。

- [training.csv](training.csv) 含三组逐轮指标。[summary.json](summary.json) 保存权重 SHA-256、验证和测试汇总，轮次从 1 开始。诊断文件里的 `source_epoch` 从 0 开始。
- [objects.csv](objects.csv) 按物体标识合并三组 IoU。invT 的正确点数由 normal 的正确点数加 `fixed` 减 `harmed` 复算。[small_parts.csv](small_parts.csv) 中 `original` 对应 normal。
- [contributions.csv](contributions.csv) 保存逐类别分数及 invT 相对 normal 的贡献。[paired_intervals.csv](paired_intervals.csv) 保存五项配对区间。后缀 `_pct` 表示百分数，`_pp` 表示百分点，其他准确率和 IoU 原值均为 0 到 1 的比例。

## 复现逆转置组的训练设置

仅需核对报告数字时，运行上面的复算脚本即可。若要重新训练，请使用 P2 历史提交 `83f7577` 的独立副本，在该副本中准备原项目环境、数据集与新的日志目录。补丁仅改变模型的法向量处理，不会随本次提交自动启用。

```sh
git apply --check results/p2_normal_alignment/model_change.patch
git apply results/p2_normal_alignment/model_change.patch
python train_partseg.py --model pointnet_part_seg --normal --log_dir invT_s42_repro --batch_size 16 --epoch 200 --learning_rate 0.001 --optimizer Adam --decay_rate 0.0001 --npoint 2048 --step_size 20 --lr_decay 0.5 --seed 42 --eval_seed 42 --num_workers 0 --checkpoint_steps 100
python test_partseg.py --log_dir invT_s42_repro --normal --num_point 2048 --num_votes 1 --eval_seed 42 --num_workers 0
```

本次实验另记录了每轮训练与验证的近奇异矩阵回退次数，并在配对评测中统计逐点改对、改错和小部件 IoU。以上命令使用仓库标准入口，仅复现主干设置和常规指标。训练未强制使用确定性算子，重训结果可能有波动。
