# 法向量路线的模型、复测与消融

[返回项目入口](../README.md#法向量路线) · [正式评测与各类 IoU](../results/normal_fusion_20261223/standard.csv) · [运行编号与权重校验值](../results/normal_fusion_20261223/manifest.json)

选用 `normal_b` 可比较相同局部复判建议下的接受规则。选用 `normal_fusion` 可评测法向量四专家门控与镜像校正。两组实验从同一份六通道 PointNet 参数出发，使用分别训练的复判头 B，**各自直接输出分割结果**。两组之间没有串联关系。

## 1　数据和推理过程

每个物体输入 2,048 个点和已知物体类别。六通道主干读入坐标与原始法向量，输入变换作用于坐标，法向量保持原值。论文中逆转置并单位化的主干对照只用于研究输入变换，本次两组复判实验均不使用该变换。两条输入路线的采样种子均为 42，单次推理，按物体标识固定有放回采样的索引。

### 局部复判与 40 维裁决

1. [PointNet 与局部复判头](../models/pointnet_part_seg_b.py)在所属类别的合法部件中计算初判概率，取置信度最低的 409 个点。每个候选点在原始三维坐标空间取 32 个近邻。法向量通过主干逐点特征和初判概率影响复判，不参与近邻距离计算。
2. `baseline` 输出初判。`legacy` 在复判最高概率大于或等于初判最高概率时采纳建议。`learned` 使用 9 维概率、20 维标签支持和 11 维位置与几何特征，经过 64 和 32 单元的 SiLU 隐藏层。仅当“仅复判正确”减“仅初判正确”的概率差严格大于 0.20 时改判。辅助收益预测只用于训练。未入选或标签一致的点不变。
3. 这组 B 在 930 件验证物体上选定，第 6 轮权重随模型打包。[裁决器复训](../partseg/acceptance_training.py)从 12,105 件训练物体提取 808,537 个分歧点，其中 449,394 个仅初判正确，338,390 个仅复判正确，20,753 个两者均错。以三分类交叉熵加 0.15 倍单点 IoU 收益的 Smooth L1 损失拟合。按类别在训练集内留出 1,201 件物体选轮数，再用全部分歧点训练 9 轮。

### 四专家门控与镜像校正

1. [法向量四专家模型](../models/pointnet_part_seg_normal_fusion.py)汇集六通道 PointNet、该实验单独训练的 B、DINOv2 视觉专家和同类检索专家。视觉专家仅从坐标投影出六幅深度图并将视觉特征映射回采样点。检索使用六通道主干提取的特征，每件物体从训练库中取最相似的 5 件同类物体，逐点匹配并加权投票。
2. [门控网络](../models/xyz_fusion/gates.py)将 78 维特征依次映射为 48、24、4 维。未进入 409 个候选点的位置屏蔽 B，六视角都不可见的位置屏蔽视觉专家。各门控在可用专家之间做 Softmax，取三个门控的平均权重，再加权融合各专家的部件概率。
3. [门控复训](../partseg/fusion_training.py)使用全部 1,867 件验证物体，分别以种子 42、7、123 训练 16 轮，AdamW 初始学习率 0.003。这批物体不能作为门控的独立复核集。三专家、随机同类、仅特征对照均单独拟合门控。
4. [镜像校正](../models/xyz_fusion/retrieval.py)在 X 和 Z 两个方向估计对称面，优先选整体匹配误差更小的方向。只对跨平面、距离和整体对称性满足要求的点混合两侧概率，对侧权重随距离增大而减小，最大为 0.5。`--no_mirror` 跳过这一步。

两条输入路线复用门控、视觉和检索的实现。法向量模型使用自己的主干、参考库和门控权重，不读取 XYZ 模型的预测。XYZ 路线的 189 维裁决、自适应检索、双分支融合、小部件空间调节及独立区域网络均不接入法向量路线。

## 2　如何复现

在项目根目录运行，需有本地数据和相应检查点，四专家模型还需要支持 BF16 的 CUDA 显卡。权重位于 `log/part_seg/<实验名>/checkpoints/best_model.pth`。

```powershell
# 原局部复判模型，在 937 件验证物体上复核三种接受方式
.\.venv\Scripts\python.exe -m tools.evaluate_normal_ablation --review_local --local normal_b

# 完整测试集，局部裁决与四专家分别推理
.\.venv\Scripts\python.exe test_partseg.py --normal --log_dir normal_b --b_policy learned --save_all_predictions
.\.venv\Scripts\python.exe test_partseg.py --normal --log_dir normal_fusion --save_all_predictions

# 11 组配对对照，分别使用迁移门控和复训门控
.\.venv\Scripts\python.exe -m tools.evaluate_normal_ablation --log_dir normal_fusion --local normal_b --controls normal_fusion_refit
.\.venv\Scripts\python.exe -m tools.evaluate_normal_ablation --log_dir normal_fusion_refit --local normal_b --controls normal_fusion_refit
```

`test_partseg.py` 保存 `metrics.json`、逐物体与逐类指标、`report.html`，加上 `--save_all_predictions` 还会导出所有预测。配对工具保存 `scores.csv`、`per_shape.csv` 和 `paired.csv`。每次输出独立保存在 `log/part_seg/<实验名>/evaluations/<运行编号>/`。验证复核只加载 `--local`，测试消融的三组门控对照来自 `--controls`。

以下命令复训裁决器和门控。上游模型保持冻结。输出名须为新目录，已完成的两次复训分别保存在 `normal_b_refit` 和 `normal_fusion_refit`。

```powershell
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg_b --normal --b_base normal_b --log_dir normal_b_run02
.\.venv\Scripts\python.exe train_partseg.py --model pointnet_part_seg_normal_fusion --normal --fusion_base normal_fusion --fit_controls --log_dir normal_fusion_run02
```

重新评测复训权重时使用对应的新实验名。门控复训沿用基础实验的参考库。`--fit_controls` 可省略，省略后该次训练不生成配对工具需要的三组对照门控。

### 迁移与依赖

本机已完成[权重打包](../tools/package_normal_fusion.py)和[参考库构建](../tools/build_xyz_bank.py)。日常推理不再导入研究目录或旧日志下的 Python 脚本。换机请复制实验的检查点与 `normal_fusion/bank/`，或按 [README](../README.md#法向量路线) 重建参考库。建库只用训练集，加载时校验输入通道、主干摘要、训练划分、采样协议、部件映射和库文件的 SHA-256。

首次从历史文件迁移时，局部模型来自 `log/part_seg/normals_local_gate_20261201`。四专家组另取 `research/normal_refiner_20261118/models/seed_42/final_epoch.pth` 和 `research/chair_dino/retrieved.pt`。本机的深度图编码器和按原训练清单重建的 16 类视觉分类头存放于 `research/xyz_main_fusion_20261218`。打包时只读取其中的视觉资源及校验清单，不加载三通道 PointNet。基础权重、训练库及逐点预测不随 Git 分发。

## 3　复测结果

全测试集 2,874 件物体，共 5,885,952 个采样位置。小部件平均 IoU 对真值点数为 1 至 102 的 681 个部件实例等权平均。“遗漏”统计这些小部件中预测为零点的个数。“误报”统计真值不存在却预测出该部件的物体与部件组合数。四列比例指标均用百分数表示。

| 模型 | 实例 mIoU | 类别 mIoU | 小部件 IoU | 点准确率 | 遗漏 | 误报 |
|---|---:|---:|---:|---:|---:|---:|
| 六通道 PointNet | 83.8679 | 79.6720 | 39.2944 | 93.5596 | 220 | 198 |
| B ＋ 置信度规则 | 84.0251 | 80.4984 | 42.5791 | 93.6076 | 195 | 210 |
| B ＋ 40 维 MLP | 84.4289 | 80.8960 | 43.3055 | 93.6972 | 195 | 185 |
| 三专家 | 84.6468 | 81.9657 | 44.4113 | 93.9658 | 188 | 194 |
| 三专家 ＋ 镜像 | 84.7757 | 82.1161 | 44.6173 | 93.9924 | 190 | 186 |
| 随机同类 ＋ 镜像 | 84.7440 | 82.1203 | 44.4961 | 93.9816 | 192 | 187 |
| 仅检索特征 ＋ 镜像 | 84.9875 | 82.2187 | 45.0352 | 94.0896 | 187 | 183 |
| 四专家 | 85.0674 | 82.3463 | 45.4486 | 94.1177 | 189 | 185 |
| 四专家 ＋ 镜像 | **85.1946** | **82.4717** | **45.4777** | **94.1488** | 193 | 175 |

[全部 11 组与 16 类结果](../results/normal_fusion_20261223/test_scores.csv) · [配对差值及区间](../results/normal_fusion_20261223/test_paired.csv) · [验证复核](../results/normal_fusion_20261223/review_scores.csv) · [复核配对差值](../results/normal_fusion_20261223/review_paired.csv)

- 在 937 件复核物体上，初判、置信度规则、40 维 MLP 的实例 mIoU 分别为 86.1387%、86.2763%、86.5978%。在完整测试集上，MLP 相对置信度规则提升 0.4038 个百分点，纠正 26,608 点，新错 21,336 点。
- 固定镜像校正后，四专家相对三专家的实例 mIoU 提高 0.4189 个百分点，95% 配对区间为 [+0.2743，+0.5641]。纠正 44,772 点，新错 35,563 点。缺失部件误报减少 11 次，小部件完全遗漏增加 3 个。
- 随机同类组随机抽取 5 件同类别训练物体。仅检索特征组保留检索相关的门控输入，但将检索专家投票权重置零。CSV 中 `three`、`random`、`feature`、`retrieved` 分别表示三专家、随机同类、仅检索特征和四专家，`_sym` 表示加镜像。所有区间统一按类别分层、按物体配对抽样 5,000 次，种子 42。局部裁决原文采用另一组抽样参数，区间端点会有差异。

### 论文存档、迁移与复训

| 法向量四专家加镜像 | 实例 mIoU | 类别 mIoU | 小部件 IoU | 点准确率 |
|---|---:|---:|---:|---:|
| 论文存档 | 85.2183 | 82.4479 | 45.4737 | 94.1500 |
| 本机迁移门控 `normal_fusion` | 85.1946 | 82.4717 | 45.4777 | 94.1488 |
| 本机重新拟合门控 `normal_fusion_refit` | 85.2076 | 82.4240 | 45.4974 | 94.1492 |

迁移门控的实例 mIoU 比论文存档低 0.0237 个百分点。六通道主干 132 个参数和缓冲张量与原主干一致。原始视觉分类头与完整中间缓存未在本机找到，现用重建的视觉分类头。现有证据不足以确定差值来源。保留原记录，不以测试集重新挑选默认门控。

单独复训的 40 维裁决器 `normal_b_refit` 得到 84.4288% 的实例 mIoU。复训门控在相同镜像设置下相对重新拟合的三专家提高 0.4319 个百分点。见[复训完整对照](../results/normal_fusion_20261223/refit_scores.csv)和[复训配对统计](../results/normal_fusion_20261223/refit_paired.csv)。两次门控消融的局部三行均使用同一份 `normal_b`。

### 两条路线的独立比较

同为 40 维裁决，XYZ 为 84.1982%，法向量为 84.4289%。已按物体标识核对这两组与法向量四专家导出的全部坐标、点顺序和真值，5,885,952 个位置完全一致。XYZ 双分支融合复测得到 85.5345% 的实例 mIoU、81.9724% 的类别 mIoU 和 44.4819% 的小部件 IoU。两种融合方案所用模块和门控训练数据不同，分数差不能单独归因于法向量。测试集此前参与过错误分析，表中结果反映这批已复用样本上的差异。
