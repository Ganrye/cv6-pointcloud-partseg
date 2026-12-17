"""Full test-set category means. Bars start at zero and use unrounded differences."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np

DEST = Path(__file__).resolve().parent / "paired"
with (DEST / "categories.csv").open(encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
names = dict(zip("Airplane Bag Cap Car Chair Earphone Guitar Knife Lamp Laptop Motorbike Mug Pistol Rocket Skateboard Table".split(),
                 "飞机 包袋 帽子 汽车 椅子 耳机 吉他 刀具 灯具 笔记本电脑 摩托车 马克杯 手枪 火箭 滑板 桌子".split()))
rows.sort(key=lambda r:float(r["instance_delta"]), reverse=True)
assert len(rows) == 16 and sum(int(r["objects"]) for r in rows) == 2874
ink, secondary, pos, neg = "#162F46", "#455D70", "#12659B", "#A3401C"
with plt.rc_context({"font.family":"Microsoft YaHei", "pdf.fonttype":42, "text.color":ink, "font.size":11,
                     "axes.unicode_minus":False}):
    fig = plt.figure(figsize=(11.6,8.3), facecolor="white")
    ax = fig.add_axes([.50,.125,.357,.731])
    ax.set(xlim=(-3.05,2.05), ylim=(15.5,-.5), yticks=[])
    ax.xaxis.set_major_locator(FixedLocator([-3,-2,-1,0,1,2]))
    ax.tick_params(axis="x", labelsize=10, colors=secondary, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#D6E0E7",lw=.75)
    ax.axvline(0,color="#627B8D",lw=1.1)
    fig.text(.036,.932,"更换裁决器后，16 类物体中有 11 类的平均 IoU 提高",fontsize=19,weight="bold")
    fig.text(.036,.889,"完整测试集   /   2,874 件物体   /   单主干，训练种子 493   /   按类别平均 IoU 的变化排序",fontsize=11,color=secondary)
    def entry(x,y,label,align="right",color=ink,bold=False):
        fig.text(x,y,label,ha=align,va="center",fontsize=11,color=color,weight="bold" if bold else "normal")
    for x,label,align in [(.036,"物体类别","left"),(.206,"物体数","right"),(.330,"40 维（%）","right"),
                          (.452,"189 维（%）","right"),(.679,"变化（百分点）","center"),(.952,"差值","right")]:
        entry(x,.836,label,align,secondary,True)
    ax.set_position([.50,.125,.357,.677])
    for i,r in enumerate(rows):
        d = float(r["instance_delta"])
        color = pos if d > 0 else neg
        y = .802 - (i+.5)*.677/16
        entry(.036,y,names[r["category"]],"left")
        entry(.206,y,r["objects"],color=secondary)
        entry(.330,y,format(float(r["instance_old"]),".3f"))
        entry(.452,y,format(float(r["instance_new"]),".3f"))
        entry(.952,y,format(d,"+.3f"),color=color,bold=True)
        ax.barh(i,d,color=color,height=.51)
    for y in (.81, .125, .125+5*.677/16):
        fig.add_artist(plt.Line2D([.035,.954],[y,y],transform=fig.transFigure,lw=.8,color="#CAD8E0"))
    fig.text(.036,.043,"差值按未舍入的结果计算。每件物体使用同一组 2,048 个采样点，只有裁决器及其接受阈值发生变化。",fontsize=10,color=secondary)
    fig.savefig(DEST/"categories.png",dpi=140)
    fig.savefig(DEST/"categories.pdf")
    plt.close(fig)
