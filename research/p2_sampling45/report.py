import argparse
import base64
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "directory", type=Path, help="Working copy containing the archived tables and figures"
)


base = parser.parse_args().directory.resolve()


def picture(name):
    data = base64.b64encode((base / "figures" / (name + ".png")).read_bytes()).decode()
    return f'<img alt="{name}" src="data:image/png;base64,{data}">'


rows = list(csv.DictReader((base / "tables/summary9.csv").open(encoding="utf-8-sig")))
labels = dict(xyz="XYZ", normal="原始法向量", invT="逆转置并单位化")
tbl = ""
for r in rows:
    scores = "".join(
        "<td>%.3f ± %.3f</td>" % (float(r[m + "_mean"]), float(r[m + "_sd"]))
        for m in ("instance_miou", "class_miou", "accuracy", "small_iou")
    )
    tbl += f"<tr><td>{int(r['n']):,}</td><td>{labels[r['model']]}</td>{scores}</tr>"
s = (
    """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PointNet 的输入点数与采样稳定性 · 第16组 P2</title>
<style>
body{background:#e9eff4;font-family:"Microsoft YaHei","PingFang SC",sans-serif;color:#172f49;line-height:1.7;margin:0}article{max-width:1020px;margin:22px auto;background:white;padding:4%}h1{font-size:clamp(24px,3vw,36px);margin:12px 0 15px;line-height:1.35}h2{font-size:21px;margin:24px 0 8px}p{margin:8px 0 15px}b,header{color:#007970}header{font-weight:bold;letter-spacing:1.2px;font-size:13px;border-bottom:1px solid #c8d6dd;padding-bottom:8px}section{border-left:4px solid #00867d;background:#edf8f6;padding:12px 16px;margin:13px 0 18px}img{width:100%;display:block;margin:12px 0 16px}aside{font-size:13px;color:#51677c}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}td,th{white-space:nowrap;padding:7px 8px;text-align:right}td:nth-child(2),th:nth-child(2){text-align:left}th{background:#172f49;color:white}tr:nth-child(6n+4),tr:nth-child(6n+5),tr:nth-child(6n+6){background:#eff5f9}tbody tr:nth-child(3n){border-bottom:1px solid #bed0dc}div{overflow:auto}footer{font-size:13px;color:#52687a;padding-top:10px;border-top:1px solid #d3e1ea;margin-top:18px}
@page{size:A4;margin:13mm}
@media print{body{background:#fff;font-size:10pt;line-height:1.55}article{padding:0;margin:0;break-after:page}article:last-child{break-after:auto}table,aside,footer{font-size:8pt}img{margin:7px auto;max-width:97%}td,th{padding:3px}h1{font-size:20pt}h2{font-size:14pt;margin:13px 0 5px}div{overflow:visible}*{print-color-adjust:exact}}
</style>
<article><header>第 16 组　/　P2 补充实验　　SHAPENETPART　　　　　01　全点评测</header>
<h1>法向量的增益能否跨采样点数保持？</h1>
<section><b>原始法向量在 15 组配对中均提高了四项指标。</b> 三档点数下，Instance mIoU 平均提高 0.955 至 1.082 个百分点。逆转置并单位化进一步提高了实例平均分，但类别平均分在 15 组中均下降。</section>
<p>三个 PointNet 均以 2,048 点训练，固定 XYZ、原始法向量和逆转置三套最优权重，分别来自第 133、123、198 轮。对相同的 2,874 个测试物体做 3 档点数 × 5 个采样种子 × 3 个模型的单次前向评测。各模型共享有放回采样的点索引，表面法向量直接取自数据集。</p>"""
    + picture("01_density")
    + """
<h2>五个采样种子的均值与波动</h2><div><table><thead><tr><th>点数</th><th>模型</th><th>Instance mIoU</th><th>Class mIoU</th><th>点准确率</th><th>小部件 IoU</th></tr></thead><tbody>"""
    + tbl
    + """</tbody></table></div>
<aside>各列采用百分数表示，± 后为样本标准差。小部件真实点数的上限分别为 25、51、102，下限均为 1。每次全点评测按已知物体类别限定合法部件，预测和真值均不存在时该部件 IoU 计 1。</aside>
<footer>训练种子固定为 42。这里的波动只来自测试采样，无法衡量重复训练带来的不确定性。2,048 点、种子 42 的结果保留为原基准，五次均值单独报告。</footer></article>
<article><header>第 16 组　/　P2 补充实验　　SHAPENETPART　　　　　02　配对分析</header>
<h1>增加输入信息后，哪些得分发生了变化？</h1>
<h2>逆转置的收益随指标变化</h2>"""
    + picture("02_paired")
    + """
<p>2,048 点时，逆转置并单位化相对原始法向量的 Instance mIoU 提高 0.176 个百分点，Class mIoU 下降 0.533 个百分点。汽车和灯具的类别平均 IoU 分别提高 2.057、1.293 个百分点，帽子、包袋、耳机则分别下降 5.413、2.980、2.785 个百分点。后三类合计只有 39 件物体，在类别等权评测中占 3/16，在实例等权评测中约占 1.36%。</p>
<h2>用同一批 512 个点复算，分离计分范围的变化</h2>"""
    + picture("03_fixed_points")
    + """
<p>同一物体与种子下，512 点是较大输入的前 512 点。逐批核对坐标、法向量及真值顺序后，从各档预测中取出相同的 512 个点计分。增加到 2,048 点输入使三种模型在这批点上的 Instance mIoU 均提高，15 次配对的方向一致。全点评测的轻微下降不能据此解释为稀疏输入更好。</p>
<p>按全部输入点计分时，原始法向量组的小部件平均 IoU 降低 3.387 个百分点。固定 512 个点计分后，降幅缩至 0.614 个百分点。改变计分点集会影响部件的可见性、小部件入选范围和 IoU 的交并计数。</p>
<footer>固定 512 点的分析只复用已保存预测，未新增训练或前向评测。结果限于三组 PointNet 初判，不涉及下游专家融合。逆转置方案同时进行了法向量单位化。</footer></article></html>"""
)
(base / "P2_采样稳定性分析.html").write_text(s, encoding="utf8")
