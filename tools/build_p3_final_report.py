"""Build the concise P3 delivery report from checked-in result tables."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/p3_20261029'


def read(name):
    with (RESULTS/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    categories=read('category_comparison.csv')
    low=read('xyz_parts_below_60.csv')
    parts=read('category_part_comparison.csv')
    comparison=json.loads((RESULTS/'comparison.json').read_text(encoding='utf-8'))
    case='03790512/bae59e64a50d3aa2f68f798d07e007b6'
    hand=[r for r in read('XYZ/analysis/per_shape_parts.csv') if r['object_id']==case]
    mean=sum(int(r['intersection'])/int(r['union']) if int(r['union']) else 1 for r in hand)/len(hand)
    original=next(r for r in read('paired_objects.csv') if r['object_id']==case)
    assert len(categories)==16 and len(low)==10 and len(hand)==6
    assert abs(mean-float(original['xyz_iou']))<1e-12
    lines=['# P3 最终评测与分析报告','',
        '日期：2026-11-01。任务：mIoU核对、逐物体结果、16类对照、失败分析及期末研究方向。以下结果来自P3对P2两份PointNet最佳权重的配对复测；本轮没有追加正式模型训练。','',
        '## 1. 评测设置与指标核对','',
        '测试集共2874个物体、16个物体类别、50个合法部件。每物体按固定种子42有放回采样2048点，共5885952个采样点，投票次数为1。两模型的采样XYZ与GT逐物体完全对齐，重复采样点保留在常规指标中。权重分别由独立验证集选定，XYZ最佳轮次133，法向量组123。','',
        '训练/验证/测试按物体去重。模型已知物体类别，仅在该类别合法部件内预测。本报告不与类别未知的设置混比。两组各只有一个训练种子，不能把单次差异认定为稳定因果收益。','',
        '| 模型 | 点准确率 | Class mIoU | Instance mIoU |','|---|---:|---:|---:|']
    for label,key in [('XYZ','XYZ'),('XYZ＋法向量','XYZ_normals')]:
        r=comparison['evaluations'][key]
        lines.append(f'| {label} | {100*r["accuracy"]:.4f}% | {100*r["class_miou"]:.4f}% | {100*r["instance_miou"]:.4f}% |')
    lines += ['',
        '部件IoU＝交集/并集；GT与预测双缺失时记为1，GT缺失但产生预测时记为0。物体mIoU对该类别所有合法部件等权平均，Instance mIoU对物体等权平均，Class mIoU先按类别求均值再对16类等权平均。诊断用的“GT存在时平均部件IoU”只对真实存在该标签的物体求均值，不能替代官方指标；pooled IoU则先累计交并集，也不是逐物体平均。','',
        '### 真实测试物体的手算复核','',
        f'以摩托车 `{case}` 的XYZ预测为例：','',
        '| 部件 | GT点数 | 预测点数 | 交集 | 并集 | 部件IoU |','|---|---:|---:|---:|---:|---:|']
    for r in hand:lines.append(f'| {r["part"]} | {r["gt_points"]} | {r["pred_points"]} | {r["intersection"]} | {r["union"]} | {100*float(r["iou"]):.4f}% |')
    lines += ['',
        f'由表逐项计算：`(0/47 + 0/108 + 346/790 + 2/16 + 0/17 + 1070/1700) / 6 = {mean:.10f}`，即 **{100*mean:.4f}%**，与逐物体导出完全一致。','',
        '补充双缺失规则的小例子：合法部件[0,1,2]、GT=[0,0,1,1]、预测=[0,0,0,1]，三个部件IoU分别为2/3、1/2、1，物体mIoU为13/18。类别A两个满分物体、类别B一个零分物体时，Instance=2/3而Class=1/2。这些例子及聚合守卫由已有测试覆盖。','',
        '全部真实预测的复算、交并集、混淆矩阵和四种点变化状态均有核对记录；[复测核验](../results/p3_20261029/validation.json)、[部件聚合核验](../results/p3_20261029/part_aggregation_check.json)、[最终交付核查](../results/p3_20261029/delivery_validation.json)。P2与P3运行环境不同，存在小幅跨环境差异，报告不混用两次逐点记录，详见[结果来源说明](../results/p3_20261029/README.md)。','',
        '## 2. 16类对照','',
        '下表每类指标为该类别内的平均物体mIoU。变化以百分点计，类别物体数也用于解释样本规模；不以极值案例代表类别总体。','',
        '| 类别 | 物体数 | XYZ mIoU | 法向量 mIoU | 变化/百分点 | 改善/退化/持平 |','|---|---:|---:|---:|---:|---|']
    for r in categories:lines.append(f'| {r["category"]} | {r["objects"]} | {100*float(r["xyz_iou"]):.2f}% | {100*float(r["normal_iou"]):.2f}% | {float(r["delta_iou_pp"]):+.2f} | {r["improved"]}/{r["degraded"]}/{r["tied"]} |')
    lines += ['',
        '完整[逐物体配对结果](../results/p3_20261029/paired_objects.csv)共2874行，[16类表](../results/p3_20261029/category_comparison.csv)共16行，[部件对照](../results/p3_20261029/category_part_comparison.csv)共50行。','',
        '## 3. 问题一：XYZ低IoU部件的原因','',
        '以GT存在时平均部件IoU低于60%筛出10个部件。名称中带有语义的部分均来自本次人工判读，尚未逐一核对官方说明。原因解释与已核实统计分开表述。','',
        '| 类别/部件 | GT存在物体数 | XYZ平均部件IoU |','|---|---:|---:|']
    for r in low:lines.append(f'| {r["category"]}/{r["part"]} | {r["test_objects_with_part"]} | {100*float(r["xyz_mean_part_iou"]):.2f}% |')
    lines += ['',
        '- **稀疏几何与有限覆盖：** 耳机18（线）仅30个训练物体含标签，已看案例中线形变化较大；摩托车34（疑似车灯）在36个测试物体中原始仅18–60点，输入去重位置中位数20，810个错点中808个流向35。数据稀缺、几何稀疏是候选原因，不能凭数量确定因果。','',
        '- **邻近结构与区域范围不稳定：** 摩托车30更突出漏到车身，31同时有误收车身点；火箭42、43的漏分均流向主体，靠近主体的位置更易错，但点数充足的侧翼也会大面积漏分。包带4则常保留上端而漏掉贴近包身的延伸段，姿态例外也更符合“突出部分易识别、贴近包身部分易遗漏”。手枪40的邻近结构解释来自用户看图，未做同等强度专项验证。','',
        '- **部件大小与平均口径：** 桌子49的193个≤200点物体中185个完全不预测标签，该组平均IoU仅0.37%；>200点组为67.38%。全部316个存在物体平均仅26.45%，而点级汇总IoU为68.33%，不矛盾。','',
        '- **标注一致性：** 用户观察到滑板46连接轴在不同物体中可能归属不同标签，记录为人工发现，尚未独立量化，不将所有低IoU归因于标注。','',
        '代表图：包带GT下延范围与XYZ预测范围的差异。红色为带子，灰色为包身，完整组图包含多个物体；统计结论来自全量14个测试包。','',
        '![包带的GT与XYZ预测](../results/p3_20261029/bag4_audit/all_cases_1.png)','',
        '## 4. 问题二：法向量改善了哪里，又损失了什么','',
        '全体物体中1739个mIoU改善、1104个退化、31个持平；139505个点由错变对，107884个由对变错，净增31621个正确点。平均提升不是所有物体获益。平均部件IoU提升至少5个百分点的有8项：','',
        '| 类别/部件 | XYZ | 法向量 | 提升/百分点 |','|---|---:|---:|---:|']
    for r in sorted(parts,key=lambda x:float(x['delta_mean_iou_present_pp']),reverse=True):
        if float(r['delta_mean_iou_present_pp'])>=5:lines.append(f'| {r["category"]}/{r["part"]} | {100*float(r["xyz_mean_iou_present"]):.2f}% | {100*float(r["normal_mean_iou_present"]):.2f}% | {float(r["delta_mean_iou_present_pp"]):+.2f} |')
    lines += ['',
        '**收益的证据：** 包带14个物体IoU全部改善。按2106个去重带子位置统计，下半段召回率从15.61%升至34.39%，上半段从61.09%升至81.45%。被修正点通常更靠近包身，且与最近包身点的表面方向差较大，支持额外方向线索有助于区分的解释，但最贴近包身的部分仍较困难。','',
        '![包带上下段配对召回率](../results/p3_20261029/normal_hypothesis_checks/bag_paired_height.png)','',
        '**退化的证据：** 平均部件IoU下降至少5个百分点的只有Motorbike33（−7.02）。其GT33正确点从638减至561，错到30从91增至152，错到35从259增至275。新增错点没有一致表现出更相似的方向或更差的法向量质量代理，原因未定。Lamp26虽平均提升19.00个百分点，但全体286个Lamp中111个物体退化；下图为大片标签被替换的例子，不代表全部Lamp。','',
        '![法向量模型的大范围退化代表](../results/p3_20261029/normal_regressions/cases_1.png)','',
        '**假设核查边界：** 351个Bag/Motorbike/Lamp物体中，未发现严重退化Lamp整体法向量质量代理明显更差；局部复杂区域既有修正也有新增错误。因此不能笼统写成“法向量算坏了”。数据少、过度依赖方向、训练随机性尚未经过控制实验。完整[假设核查](../results/p3_20261029/normal_hypothesis_checks/README.md)与[退化材料](../results/p3_20261029/normal_regressions/README.md)分别保存。','',
        '## 5. 问题三：小部件是否被大部件吸收','',
        '主分析用同物体GT点数占比≤5%定义小部件，最大部件由每物体GT数量确定，并列时合并目标。2874个测试物体共有8269个真实存在部件实例，其中681个小部件实例分布于547个物体；不是681个独立物体。','',
        '| 统计项 | 结果 |','|---|---:|',
        '| 小部件GT点数 / 错点数 | 29822 / 10748 |',
        '| 错点流向点数更多的部件 | 96.08% |',
        '| 错点流向物体最大部件 | 71.93% |',
        '| 至少一半GT点归入最大部件 | 216/681个实例 |',
        '| 全部GT点归入最大部件 | 121个实例 |',
        '| 小部件IoU<20%且最大部件IoU≥80% | 257个实例 |','',
        '不同小部件阈值下，错点主要流向更大部件的方向保持一致。Motorbike34最突出，34/36个实例至少一半点被归为最大部件；Table49错点分流到47和48；Lamp26主要错到27而非最大部件；Guitar19小实例的错误率仅1.06%。小部件不必然失败，错点流向占比高也不等于多数自身点丢失。','',
        '反向最大部件误入小部件也有16811点，低IoU可能同时受漏分与误收影响。大部件本身点数多，统计流向不能单独证明模型具有独立的大标签偏好。“现象明显”为描述性结论，不代表完成统计显著性检验或因果验证。','',
        '![逐类别小部件吸收统计，n为部件实例数](../results/p3_20261029/small_part_absorption/category_absorption.png)','',
        '全部16类及28个类别—部件组合见[小部件分析](../results/p3_20261029/small_part_absorption/README.md)。','',
        '## 6. 未来研究与交付范围','',
        '保留四个方向：增加独立训练物体及形态覆盖；引入部件语义知识；PointNet初判后对可疑区域局部复判；核查法向量估计、坐标变换及效果。具体动机、最小对照、成本和限制见[研究方向讨论](后续研究方向讨论.md)。这些均未启动实施，语义先验/类Jev小模型路线因工作量较大暂缓，不计划付费调用API。','',
        '本轮P3五项职责均已形成材料：指标手算与复算、逐物体导出、16类表、失败分析、研究方向。代码与文档在xhb分支交付，P3不再制作额外交接压缩包。','',
        'GitHub保存报告、结果表、代表图、验证记录和分析工具；权重、原始数据及5748个逐点预测NPZ仍为本地输入，不纳入本次Git提交。报告图片可直接阅读；要复用全量交互查看器或重新做预测级分析，需另行准备相应本地输入，见[使用说明](P3评测与分析.md)。','',
        '本文结论仅覆盖当前单种子模型及固定测试采样。部分部件名称和标注问题来自人工观察，证据强度已分别注明；本次研究方向受既有test分析启发，未来选参数应使用验证集，不能宣称该测试集从未被观察。','']
    path=ROOT/'docs/P3最终评测与分析报告.md'
    path.write_text('\n'.join(lines),encoding='utf-8')
    print(f'Built {path.name}; real-object hand calculation matches exported mIoU.')


if __name__=='__main__':main()
