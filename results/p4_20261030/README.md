# P4 可视化与案例材料

负责人 nzy；2026-10-31 完成。沿用原目录名保留历史选例来源。

已在 RTX 4060 Laptop 上使用 P2 两份 best 完成各 2,874 个物体的测试并导出全部 NPZ，A/B 同点同 GT 核验及指标重算通过。六项总体指标与 P2 最大差为 0.00327564 个百分点；存在逐物体差异，详细边界见报告。

## 交付入口

| 内容 | 文件 |
|---|---|
| P4 报告文字与复测结论 | [P4_RESULTS.md](../../docs/P4_RESULTS.md) |
| 两页汇报 | [P4_midterm.pptx](P4_midterm.pptx) |
| 五例身份、选样依据与分析 | [cases.md](cases.md)、[cases.csv](cases.csv) |
| 双视角 GT/A/B/错误点图 | [figures/final/](figures/final/) |
| 单视角汇报图 | [figures/slides/](figures/slides/) |
| 原始数组/图片/参数哈希 | [正式图 manifest](figures/final/render_manifest.json) |
| P2 与 P4 精确总体对照 | [metrics_comparison.csv](reproduction/metrics_comparison.csv) |
| 16 类、逐物体与 P2 对照 | [类别](reproduction/per_category_reference_differences.csv)、[逐物体](reproduction/per_object_reference_differences.csv) |
| 本机 A/B 完整比较 | [comparison.json](reproduction/comparison.json)、[类别](reproduction/category_comparison.csv)、[全部配对物体](reproduction/paired_objects.csv) |
| 配置、指标、预测索引与 P2 原测副本 | [XYZ](reproduction/XYZ/)、[XYZ_normals](reproduction/XYZ_normals/)、[summary.json](reproduction/summary.json) |
| 本机环境、依赖、数据、权重核对 | [environment/](environment/README.md) |
| 对 P2 交付的复核 | [P4_REVIEW_P2.md](../../docs/P4_REVIEW_P2.md) |
| 来源、复用与新增 | [sources.md](sources.md) |

C01–C04 沿用 P3 诊断 ID，并在 P4 复测前冻结；C05 来自推理前按类别/文件顺序预选的 Chair 展示物体，均不是全体随机样本。图和分数来自本机新预测，包含改善与退步。

大文件保留于本机被 Git 忽略的 `data/`、`log/`、`.venv/`，当前目录包含可提交的代码、结果和汇报材料。尚需另一位组员人工审阅后按组内 PR 流程合并。
