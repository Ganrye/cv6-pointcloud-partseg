# P4 本机环境核验

核验日期：2026-10-31，电脑为 RTX 4060 Laptop GPU，驱动 592.82。

- Python 3.11.9；项目独立环境 `.venv`。
- PyTorch 2.7.1+cu128、CUDA runtime 12.8。
- NumPy 2.4.6、Matplotlib 3.11.2、tqdm 4.70.1。
- `pip check` 无依赖冲突；项目测试入口导入成功。
- CUDA 张量计算通过；PointNet 的 3 通道与 6 通道随机 eval 前向输出均为 `[1,128,50]`，数值有限、对数概率归一化检查通过。

详细信息见 [environment_check.json](environment_check.json)，全部已安装包版本见 [requirements-freeze.txt](requirements-freeze.txt)。冻结文件记录实际安装状态，CUDA 版 torch 的软件源为 PyTorch 官方 cu128 仓库。

Python 补丁版本与 P2 记录的 3.11.17 不同；其余未逐项记录的间接依赖也不能宣称完全一致。`environment_check.json` 记录的是先行环境检查；之后的完整权重测试另见下列记录。

## 正式数据与完整复测

- [数据下载及压缩包 CRC/SHA256](dataset_download.json)：含下载来源与未独立取得发布方校验值的边界。
- [数据划分/采样/标签核对](dataset_check.json)：划分指纹与 P2 权重元数据相符，16 类预选样本检查通过。
- [权重部署与完整加载结果](weights_preparation.json)：两份 best SHA256 一致，模型加载及各 2,874 个物体的完整测试成功。
- [完整结果摘要](../reproduction/summary.json)、[P4 报告](../../../docs/P4_RESULTS.md)：记录实际指标和差异。

完整复测使用 `batch_size=4`、每物体 2,048 点、`eval_seed=42`、`num_votes=1`，未进行训练。原始数据、权重与全部预测保留本机，实际测试配置在 `reproduction/XYZ/` 与 `reproduction/XYZ_normals/` 中归档。
