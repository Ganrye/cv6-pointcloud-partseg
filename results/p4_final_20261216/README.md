# P4 最终模型可视化与案例分析

负责人：宁梓烨（nzy）。本目录是后期新增交付；中期基线复测与五组案例仍保存在 [p4_20261030](../p4_20261030/README.md)。两套材料比较对象不同，不互相替代。

## 工作范围

基于组员导出的最终模型预测，完成数据配对核验、科学绘图、案例统计和来源记录。本机未训练或推理最终模型；第二机完整复测仅针对原始 PointNet 基线，见 [P4_RESULTS](../../docs/P4_RESULTS.md)。

## 交付文件

- `figures/*_comparison.png`：GT、PointNet 初判、局部复判＋MLP 最终预测及同一区域放大。
- `figures/*_changes.png`：错变对（绿）、对变错（红）、其他点（灰）。
- [case_metrics.csv](case_metrics.csv)：逐物体 IoU、错误点及变化统计；IoU 为 0—1，差值列单位为百分点。
- [part_metrics.csv](part_metrics.csv)：逐部件 TP/FP/FN、GT 点数及 IoU。
- `data/*.npz`：仅两例小型配对数组，包含物体 ID、float32 坐标、GT、初判、最终预测和采样索引；附带法向量路线标签，但本次两例分析统一使用 XYZ。
- [case_analysis.json](provenance/case_analysis.json)：选样理由、来源版本、坐标恢复、投影与逐部件证据。
- [independent_data_check.json](provenance/independent_data_check.json)：独立解析、采样配对、标签映射、指标重算和哈希核验结果。

## 案例与结论

| 案例 | XYZ 初判物体 IoU | 完整方案物体 IoU | 错误点 | 错变对 | 对变错 |
|---|---:|---:|---:|---:|---:|
| F01 Lamp | 57.44% | 98.87% | 62 → 1 | 61 | 0 |
| F02 Bag | 76.58% | 69.12% | 53 → 93 | 3 | 43 |

Lamp 的 Part 26 含 51 个 GT 采样位置，命中数从 0 增至 50。Bag 的 Part 4 误报从 38 增至 81，全部 43 个新增误改均为 GT Part 5 被改为 Part 4。部件数字是标签编号，不据此附加未经核实的语义名称。

两例是从组员公开的 48 个展示物体中事后挑选的改善/退步诊断案例，不是随机样本，不能替代全测试集统计。比较对象是初判与完整方案，不能把全部改善或误改单独归因于 MLP。2,048 是有放回采样的位置数，不保证为不同的原始点。

## 来源与版本

仓库：https://github.com/Ganrye/cv6-pointcloud-partseg

锁定提交：`ccecb744aea23c334a8d7ab7bddacfc0e00c3d8b`。

上游配对导出：`assets/demo_samples.js`；Git blob：`a1a6a6ca7dfe19269dcf247a4dbcf237813d21b1`；SHA256：`e951c856be5ce62444dda36ef26f6337e934bcfb8a91bd35dae253e15444769a`。

`source/` 保留对应导出、原浏览器查看器和实验说明，作为冻结的来源证据，不是另一个模型实现。5 组标签依次为 GT、XYZ 初判、XYZ 完整方案、法向量初判、法向量完整方案。完整测试集 84.198% / 84.429% 是组员报告的成绩，本目录仅核验案例，未重跑 2,874 个物体的最终模型测试。

源坐标为 int16 量化；绘图坐标根据原始物体、seed 42 和固定采样协议恢复为 float32，GT 与顺序完全核对，量化差异见核验记录。GT/初判/最终预测统一视角、坐标范围与颜色；局部显示同一投影窗口的点并增加留白，未修改标签。

## 重新生成与核验

在仓库根目录使用现有 Python 环境，依赖为 NumPy、Matplotlib。无需权重、训练或 GPU。原始 ShapeNetPart 数据不随本目录上传；如存放在其他位置，替换 `--raw-root` 路径。

```powershell
.venv\Scripts\python.exe tools/p4_final_cases.py --raw-root data/shapenetcore_partanno_segmentation_benchmark_v0_normal
.venv\Scripts\python.exe tools/verify_final_cases.py --raw-root data/shapenetcore_partanno_segmentation_benchmark_v0_normal
```

第一条重新生成四张图、两例 NPZ、CSV 与案例记录；第二条独立重算并核对来源、原始采样和两张 CSV 表。输出默认写入本目录。省略 `--raw-root` 时使用仓库默认数据目录；数据缺失会明确报错，不会将正式结果替换为量化坐标版本。查看图片和表格不需要下载原始数据，重新恢复坐标及完整核验才需要原始数据。

本次绘图与核验使用 NumPy 2.4.6、Matplotlib 3.11.2。复用现有可用环境即可，无需为这两个工具覆盖安装旧版训练依赖。不同绘图库版本可能改变图片样式；指标核验以配对数组为准。

PPT、整合稿、预览截图、压缩包、环境目录、模型权重和完整数据集均不属于本目录交付。
