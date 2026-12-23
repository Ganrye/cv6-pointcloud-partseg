import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib import ticker
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "directory", type=Path, help="Working copy containing the archived tables and figures"
)


plt.switch_backend("Agg")
here = parser.parse_args().directory.resolve()
out = here / "figures"
out.mkdir(exist_ok=True)
df = pd.read_csv(here / "tables/runs45.csv")
pairs = pd.read_csv(here / "tables/paired.csv")
assert len(df) == 45
font = next(
    (
        name
        for name in (
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "SimHei",
            "PingFang SC",
        )
        if name in {f.name for f in fm.fontManager.ttflist}
    ),
    None,
)
if not font:
    raise SystemExit("A Chinese font such as Noto Sans CJK SC or Microsoft YaHei is required.")
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 11,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.bottom": True,
        "axes.edgecolor": "#a9b8c6",
        "axes.labelcolor": "#415872",
        "xtick.color": "#405773",
        "ytick.color": "#405773",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 6,
    }
)
navy = "#162F4C"
muted = "#50657E"
colors = ["#40628E", "#00867D", "#C45617"]
labels = ["XYZ", "XYZ + 原始法向量", "XYZ + 逆转置法向量（单位化）"]
keys = ["xyz", "normal", "invT"]
marks = ["o", "s", "^"]
ns = [512, 1024, 2048]


def setup(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", c="#DFE6ED", lw=0.8)
    ax.set_xlim(-0.32, 2.32)
    ax.set_xticks([0, 1, 2], ["512", "1,024", "2,048"])


def put(fig, x, y, t, sz=12, color=navy, weight="normal", ha="left"):
    return fig.text(x, y, t, fontsize=sz, c=color, fontweight=weight, ha=ha, va="center")


def save(fig, k):
    for ext, dpi in [("png", 300), ("pdf", 250), ("svg", 180)]:
        fig.savefig(out / (k + "." + ext), dpi=dpi, facecolor="white")
    fig.savefig(out / (k + "_preview.png"), dpi=100)
    plt.close(fig)


def draw(ax, col, i, k):
    tab = df[df.model == k].groupby("n")[col]
    x = np.arange(3) + (i - 1) * 0.06
    y = tab.mean().values
    e = tab.std().values
    ax.errorbar(
        x,
        y,
        yerr=e,
        color=colors[i],
        lw=2,
        marker=marks[i],
        ms=6.5,
        mec="white",
        mew=1,
        elinewidth=1.45,
        capthick=1.2,
        capsize=4,
        zorder=3 + i,
    )


def rng(ax, vals, step):
    lo = np.floor((min(vals) - step * 0.37) / step) * step
    hi = np.ceil((max(vals) + step * 0.37) / step) * step
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(step))


fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.85))
fig.subplots_adjust(left=0.059, right=0.986, top=0.731, bottom=0.20, wspace=0.23)
handles = [
    Line2D([], [], color=colors[i], lw=2, marker=marks[i], ms=6, label=labels[i]) for i in range(3)
]
fig.legend(
    handles=handles,
    ncol=3,
    loc="center",
    bbox_to_anchor=(0.5, 0.925),
    frameon=False,
    fontsize=12,
    labelcolor=navy,
    columnspacing=3,
)
for ax, (m, title, step) in zip(
    axes,
    [
        ("instance_miou", "(a)  实例平均 IoU（%）", 0.4),
        ("class_miou", "(b)  类别平均 IoU（%）", 0.8),
        ("small_iou", "(c)  小部件平均 IoU（%）", 1),
    ],
):
    setup(ax)
    ax.set_title(title, color=navy, fontsize=13.5, fontweight="bold", pad=12)
    tab = df.groupby(["n", "model"])[m].agg(["mean", "std"])
    for i, k in enumerate(keys):
        draw(ax, m, i, k)
    rng(ax, np.r_[tab["mean"] - tab["std"], tab["mean"] + tab["std"]], step)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f" if step != 1 else "%.0f"))
put(fig, 0.51, 0.094, "每件物体的采样点数", 11.5, navy, "bold", "center")
put(
    fig,
    0.51,
    0.038,
    "每个标记为 5 个采样种子的均值，误差线为 ±1 个样本标准差。小部件按当次采样中真实点数占比大于 0 且不超过 5% 界定。",
    10,
    muted,
    ha="center",
)
save(fig, "01_density")
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.50))
fig.subplots_adjust(left=0.073, right=0.98, top=0.80, bottom=0.225, wspace=0.19)
for ax, (p, title, color) in zip(
    axes,
    [
        ("normal-xyz", "(a)  原始法向量相对 XYZ", colors[1]),
        ("invT-normal", "(b)  逆转置并单位化相对原始法向量", colors[2]),
    ],
):
    setup(ax)
    ax.set_title(title, color=navy, fontsize=13, fontweight="bold", pad=12)
    d = pairs[(pairs.metric == "instance_miou") & (pairs.comparison == p)].sort_values("n")
    vals = d[[f"seed_{s}" for s in range(42, 47)]].to_numpy()
    avg = vals.mean(1)
    step = 0.10 if p == "invT-normal" else 0.15
    rng(ax, np.r_[vals.ravel(), avg + step * 1.1], step)
    if ax.get_ylim()[0] < 0:
        ax.axhline(0, c="#50657E", ls=(0, (4, 3)), lw=1.2)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    for j, row in enumerate(vals):
        ax.scatter(
            j + np.linspace(-0.135, 0.135, 5),
            row,
            s=44,
            facecolor=color,
            edgecolor="white",
            lw=0.6,
            zorder=5,
            alpha=0.91,
        )
        ax.plot(
            [j - 0.20, j + 0.20], [avg[j]] * 2, color=navy, lw=2.5, solid_capstyle="round", zorder=4
        )
        y = vals.max() + step * 0.58
        ax.text(
            j,
            y,
            f"{avg[j]:+.3f}",
            ha="center",
            va="center",
            color=navy,
            fontsize=11.5,
            fontweight="bold",
        )
    hi = max(vals.ravel()) + 0.98 * step
    ax.set_ylim(ax.get_ylim()[0], hi)
put(fig, 0.5, 0.94, "Instance mIoU 配对差值（百分点）", 14.2, navy, "bold", "center")
put(fig, 0.52, 0.112, "每件物体的采样点数", 11.5, navy, "bold", "center")
put(
    fig,
    0.52,
    0.047,
    "每组圆点从左到右对应采样种子 42 至 46，横线和数字表示平均差值。两图纵轴刻度不同。",
    10,
    muted,
    ha="center",
)
save(fig, "02_paired")
fixed = pd.read_csv(here / "tables/common_points.csv")
for col in ["instance_miou", "class_miou", "accuracy", "small_iou"]:

    def first(data):
        return data[data.n == 512].set_index(["model", "seed"])[col].sort_index()

    assert np.allclose(first(fixed), first(df), atol=1e-9, rtol=0)
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.55))
fig.subplots_adjust(left=0.15, right=0.968, top=0.737, bottom=0.15, wspace=0.18)
cc = ["#526D96", "#008779"]
leg = [
    Line2D([], [], marker="o", color=c, lw=0, ms=8, label=t)
    for c, t in zip(cc, ["对全部输入点计分", "固定同一批 512 个点计分"])
]
fig.legend(
    handles=leg,
    ncol=2,
    loc="center",
    bbox_to_anchor=(0.55, 0.842),
    frameon=False,
    fontsize=11.5,
    labelcolor=navy,
    columnspacing=2,
    handletextpad=0.25,
)
for index, (ax, m, title, lim, inc) in enumerate(
    zip(
        axes,
        ["instance_miou", "small_iou"],
        ["(a)  实例平均 IoU", "(b)  小部件平均 IoU"],
        [(-0.50, 0.71), (-4.32, 0.96)],
        [0.2, 1.0],
    )
):
    ax.set_title(title, color=navy, fontsize=13, fontweight="bold", pad=8)
    ax.set_xlim(lim)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0], ["XYZ", "原始法向量", "逆转置并单位化"] if index == 0 else [""] * 3)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(inc))
    ax.grid(axis="x", color="#e1e7ed", lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#70879A", lw=1.2)
    for i, k in enumerate(keys):
        y = 2 - i
        vs = []
        for src in [df, fixed]:
            d = src[src.model == k].pivot(index="seed", columns="n", values=m)
            vs.append((d[2048] - d[512]).mean())
        ax.plot(vs, [y, y], lw=2.6, color="#C9D4DF", zorder=2)
        for j, (v, c) in enumerate(zip(vs, cc)):
            ax.scatter(v, y, color=c, s=82, edgecolors="white", lw=1, zorder=4)
            ax.annotate(
                f"{v:+.3f}",
                (v, y),
                xytext=(9 if j else -9, 0),
                textcoords="offset points",
                ha="left" if j else "right",
                va="center",
                fontsize=11.5,
                fontweight="bold",
                color=c,
                bbox=dict(fc="white", ec="none", pad=0.6),
            )
put(
    fig,
    0.54,
    0.94,
    "输入从 512 点增加到 2,048 点后的平均变化（百分点）",
    14.0,
    navy,
    "bold",
    "center",
)
put(
    fig,
    0.53,
    0.037,
    "两种计分方式共用同一组预测。差值为 2,048 点输入得分减去 512 点输入得分，再对 5 个采样种子取均值。",
    10,
    muted,
    ha="center",
)
save(fig, "03_fixed_points")
