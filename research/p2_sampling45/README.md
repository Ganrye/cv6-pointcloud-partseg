# P2 采样复核与复评

[附录 A 的结果、图表与数据口径](../../results/p2_sampling45/) · [第 4.4 节原三组主干对照](../../results/p2_normal_alignment/)

以下命令从当前仓库根目录运行。脚本使用断言核对记录，请勿启用 Python 的 `-O` 选项。

## 1. 仅用仓库核对结果

```sh
python research/p2_sampling45/verify.py
python results/p2_normal_alignment/verify.py
```

第一条只用 Python 标准库。脚本核对三组权重的摘要与最佳轮次，从 43,110 行逐物体得分复算 45 组实例与类别 mIoU，并检查逐类别分数、九组汇总、逐种子配对、固定计分点的差值、工作簿对应列和 HTML 中的三张图片。第二条需 NumPy，用于复核原主干对照、选模记录与物体配对自助抽样区间。均无需原始数据、GPU 或权重。

## 2. 从已导出预测重新计分

逐点复算另需本地共享的 `P2_完整复算包.zip`。将其解压到独立工作目录，以下用 `work` 作为示例。确认目录中有 `protocol.json`、`raw/objects.npz`、15 对预测 NPZ 和相应的 JSON 记录。两条命令只依赖 NumPy，输出至工作目录的 `tables/`，会刷新同名表格。

```sh
python research/p2_sampling45/summarize.py work
python research/p2_sampling45/common_points.py work
```

第一条重新累计所有合法部件的交并计数，核对原始评测记录。第二条检查真值前缀，并在固定 512 个点上重新计分。如果还需校验实际坐标、法向量和点顺序，按下一节准备源码与数据集，然后为第二条命令加上 `--source ../p2-source --data data/shapenetcore_partanno_segmentation_benchmark_v0_normal`。这些步骤均不调用模型。

## 3. 从三组已有权重评测

原评测基于 P2 历史代码和逆转置补丁，正式主框架的目录结构后来有调整。可从包含项目历史的本地仓库创建独立源码副本，避免在主工作区应用补丁。

```sh
git worktree add --detach ../p2-source 83f7577e5fdcfc3cb3236231cdef4a2c05cfb41d
git -C ../p2-source apply --check results/p2_normal_alignment/model_change.patch
git -C ../p2-source apply results/p2_normal_alignment/model_change.patch
```

原记录使用 Python 3.11.17、NumPy 2.4.6、PyTorch 2.7.1+cu128 和 tqdm。三个 `.pth` 分别来自 XYZ 第 133 轮、原始法向量第 123 轮、逆转置并单位化第 198 轮，均在验证集上选模。数据集与权重单独保管。将示例路径替换为实际位置，先在 CPU 上核对划分、权重摘要、加载和采样设置。

```sh
python research/p2_sampling45/run45.py --source ../p2-source --data data/shapenetcore_partanno_segmentation_benchmark_v0_normal --xyz weights/xyz.pth --normal weights/normal.pth --invt weights/invt.pth --out work-new --check-only
```

只有去掉 `--check-only` 才会启动 CUDA 推理，要求输出目录尚不存在。评测使用批大小 16 和单次前向，不更新模型参数。输出包含各组逐点标签、原始评测 JSON 和校验记录，再按第 2 节将工作目录改为 `work-new` 进行复算。不同硬件与软件版本可能产生微小数值差异。原实验对进度条刷新间隔有本地调整，历史源码的字节摘要保存在协议中。

## 4. 生成图表与工作簿

使用第 2 节得到的目录，或把 `results/p2_sampling45` 复制到独立目录 `work`。绘图需要 pandas、Matplotlib 和可用的中文字体，Excel 需要 XlsxWriter。HTML 内嵌 PNG，离线可读，文字分析对应本次固定实验。

```sh
python research/p2_sampling45/charts.py work
python research/p2_sampling45/workbook.py work
python research/p2_sampling45/report.py work
```

仓库保留三张 PNG。作图脚本还可生成用于排版的 PDF、SVG 和小尺寸预览。
