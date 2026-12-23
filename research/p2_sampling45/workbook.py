"""Create Excel tables from the audited evaluation CSV files."""

import argparse
import csv
from pathlib import Path

import xlsxwriter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "directory", type=Path, help="Working copy containing the archived tables and figures"
)


base = parser.parse_args().directory.resolve()


def rows(name):
    with (base / "tables" / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


wb = xlsxwriter.Workbook(base / "P2_45组评测.xlsx")
wb.set_properties({"title": "ShapeNetPart · 采样点数与法向量对照", "author": "第16组 · P2"})


def style(**kwargs):
    return wb.add_format(
        {
            "font_name": "Microsoft YaHei",
            "font_size": 10,
            "font_color": "#18304B",
            "valign": "vcenter",
            "align": "center",
            **kwargs,
        }
    )


title = style(
    bg_color="#142F50", font_color="white", bold=True, font_size=14, align="left", indent=1
)
note = style(bg_color="#E9F3FA", font_color="#314F65", align="left", indent=1, text_wrap=True)
head = style(bg_color="#216276", font_color="white", bold=True, text_wrap=True)
palette = ["#FFFFFF", "#F1F6FB"]
text = [style(bg_color=c) for c in palette]
value = [style(bg_color=c, num_format="0.0000") for c in palette]
diff = [style(bg_color=c, num_format="+0.0000;-0.0000;0.0000") for c in palette]
score = [style(bg_color=c, font_color="#007066", bold=True, num_format="0.0000") for c in palette]
models = {"xyz": "XYZ", "normal": "原始法向量", "invT": "逆转置并单位化"}
metrics = dict(
    instance_miou="Instance mIoU",
    class_miou="Class mIoU",
    accuracy="点准确率",
    small_iou="小部件 IoU",
    matched_small_iou="共同小部件 IoU",
)


def sheet(name, h, txt, cols, widths, freeze=2):
    ws = wb.add_worksheet(name)
    ws.hide_gridlines(2)
    ws.set_zoom(90)
    ws.merge_range(0, 0, 0, len(cols) - 1, h, title)
    ws.merge_range(1, 0, 1, len(cols) - 1, txt, note)
    ws.set_row(0, 36)
    ws.set_row(1, 40)
    ws.set_row(3, 38)
    ws.set_row(2, 6)
    ws.write_row(3, 0, cols, head)
    for i, w in enumerate(widths):
        ws.set_column(i, i, w)
    ws.freeze_panes(4, freeze)
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0, 3)
    ws.set_tab_color("#00867D" if name in ["结果概览", "配对比较"] else "#506F91")
    return ws


def table(ws, data, symbols, group=1):
    for i, row in enumerate(data):
        assert len(row) == len(symbols)
        ws.set_row(i + 4, 24)
        for j, (v, t) in enumerate(zip(row, symbols)):
            f = {"s": text, "i": text, "v": value, "d": diff, "h": score}[t][i // group % 2]
            ws.write(i + 4, j, v if t == "s" else (int(v) if t == "i" else float(v)), f)
    ws.autofilter(3, 0, len(data) + 3, len(symbols) - 1)


cols = [f"{m}\n{k}" for m in metrics.values() for k in ["均值", "标准差"]]
w = sheet(
    "结果概览",
    "01    不同采样点数下的 PointNet 表现",
    "三个模型均以 2,048 点训练，训练种子固定为 42。均值单位为 %，标准差单位为百分点。每组含 5 个采样种子，每次评测均覆盖相同的 2,874 件测试物体。",
    ["采样点数", "模型"] + cols,
    [12, 21] + [17, 14] * 5,
)
table(
    w,
    [
        [r["n"], models[r["model"]]] + [r[k + "_" + v] for k in metrics for v in ["mean", "sd"]]
        for r in rows("summary9")
    ],
    "ishv" + "vv" * 4,
    3,
)
w = sheet(
    "配对比较",
    "02    同一批采样点上的模型差值",
    "差值按前者减后者计算，单位为百分点。正值次数统计左侧模型在 5 个采样种子中的胜出次数，不能视作独立训练重复。",
    ["采样点数", "模型差值", "指标", "均值", "标准差", "正值次数"] + list(map(str, range(42, 47))),
    [12, 32, 21, 13, 13, 12] + [12] * 5,
)
table(
    w,
    [
        [
            r["n"],
            " − ".join(models[t] for t in r["comparison"].split("-")),
            metrics[r["metric"]],
            r["mean"],
            r["sd"],
            r["wins"],
        ]
        + [r["seed_" + str(s)] for s in range(42, 47)]
        for r in rows("paired")
    ],
    "issdvi" + "d" * 5,
    5,
)
w = sheet(
    "45组明细",
    "03    逐次评测结果",
    "指标单位为 %。小部件满足 1 ≤ 真实点数 ≤ 采样点数 × 5%。共同小部件为同一采样种子下，在三档点数中都符合定义的同一物体、同一部件。",
    [
        "点数",
        "采样种子",
        "模型",
        "物体数",
        *metrics.values(),
        "小部件数",
        "共同小部件数",
        "逆转置保护次数",
    ],
    [10, 12, 20, 12] + [18] * 5 + [12, 15, 16],
    3,
)
table(
    w,
    [
        [r["n"], r["seed"], models[r["model"]], r["objects"]]
        + [r[k] for k in metrics]
        + [r["small_count"], r["matched_small_count"], r["invT_fallback"]]
        for r in rows("runs45")
    ],
    "iisihvvvviii",
    3,
)
w = sheet(
    "点数变化",
    "04    每件物体从 512 点增加至 2,048 点",
    "差值为 2,048 点得分减去 512 点得分，单位为百分点。在不同点数下，真实部件是否出现、是否属于小部件均可能变化。",
    ["模型", "指标", "均值", "标准差"] + list(map(str, range(42, 47))),
    [22, 22, 14, 14] + [13] * 5,
)
table(
    w,
    [
        [models[r["model"]], metrics[r["metric"]], r["mean"], r["sd"]]
        + [r["seed_" + str(s)] for s in range(42, 47)]
        for r in rows("density")
    ],
    "ssdv" + "d" * 5,
    5,
)
w = sheet(
    "类别明细",
    "05    各物体类别的平均分割表现",
    "每一行对应一次评测中一个物体类别的平均 IoU，单位为 %。各物体在类别内等权。",
    ["采样点数", "采样种子", "模型", "物体类别", "物体数", "平均 IoU"],
    [15, 15, 24, 19, 16, 17],
)
table(
    w,
    [
        [r["n"], r["seed"], models[r["model"]], r["category"], r["count"], r["iou_pct"]]
        for r in rows("categories")
    ],
    "iissiv",
    16,
)
w = sheet(
    "固定评测点",
    "06    固定 512 个点的配对复算",
    "逐物体核对了坐标和表面法向量的顺序。三档输入均只在同样的前 512 个点上计分，小部件按这 512 点中的真实点数 1 至 25 界定。此页仅用于解释采样变化，不替代标准全点评测。",
    ["输入点数", "计分点数", "采样种子", "模型", *list(metrics.values())[:4], "小部件数"],
    [12, 12, 12, 21, 19, 18, 15, 18, 15],
    3,
)
table(
    w,
    [
        [r["n"], r["fixed_points"], r["seed"], models[r["model"]]]
        + [r[k] for k in list(metrics)[:4]]
        + [r["small_count"]]
        for r in rows("common_points")
    ],
    "iiishvvvi",
    3,
)
wb.close()
