"""Plot all three initialization seeds and the corresponding means for the full validation set."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
with (ROOT / 'results.csv').open(encoding='utf8') as stream:
    rows = [r for r in csv.DictReader(stream) if r['split'] == 'all']
names = ['SiLU', 'ReLU', 'GELU', 'LeakyReLU']
seeds = ['493', '494', '495']
keys = ['instance', 'category', 'small']
titles = ['实例平均交并比', '类别平均交并比', '小部件平均交并比']
ink, blue, muted = '#172f49', '#005caa', '#435d75'
markers = ['o', 's', '^']

with mpl.rc_context({'font.family': 'Microsoft YaHei', 'text.color': ink, 'axes.unicode_minus': False,
                     'font.size': 13, 'xtick.color': muted, 'ytick.color': ink}):
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), facecolor='white')
    fig.subplots_adjust(left=.109, right=.931, top=.75, bottom=.16, wspace=.51)
    fig.text(.028, .90, '裁决器激活函数对分割效果的影响', fontsize=25, weight='bold')
    fig.text(.029, .823, '仅坐标路线   /   验证集 1,867 个物体   /   每种激活函数训练 3 次', color=muted, fontsize=15)
    handles = [Line2D([], [], marker=m, lw=0, markerfacecolor='white', markeredgewidth=1.6,
                      color=muted, markersize=8, label='种子 '+s) for m, s in zip(markers, seeds)]
    handles.append(Line2D([], [], marker='D', lw=0, color=blue, markersize=9, label='均值'))
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.987, .954), ncol=4,
               handletextpad=.25, columnspacing=1, frameon=False)
    for col, (ax, key, title) in enumerate(zip(axes, keys, titles)):
        values = np.empty((4, 3))
        for i, name in enumerate(names):
            for j, seed in enumerate(seeds):
                value, = [float(r[key]) for r in rows if r['activation'] == name and r['seed'] == seed]
                values[i, j] = value
        assert np.isfinite(values).all()
        means = values.mean(axis=1)
        ax.set_title(title+'（%）', loc='left', fontsize=15, weight='bold', pad=12)
        ax.set_ylim(3.52, -.52)
        ax.set_yticks(range(4), names if col == 0 else ['']*4, fontsize=15)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dde5ed', linewidth=1)
        for y in [-.5, .5, 1.5, 2.5, 3.5]:
            ax.axhline(y, color='#d0dce8', lw=1, zorder=0)
        for j, marker in enumerate(markers):
            ax.scatter(values[:, j], np.arange(4)+[-.28, -.095, .095][j], marker=marker, s=68,
                       edgecolors=muted, facecolors='white', lw=1.6)
        ax.scatter(means, np.arange(4)+.28, marker='D', s=98, color=blue, zorder=3)
        for i, value in enumerate(means):
            ax.text(1.035, i, f'{value:.3f}', transform=ax.get_yaxis_transform(), va='center',
                    fontsize=14, color=blue, weight='bold' if value == means.max() else 'normal')
        ax.margins(x=.12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.ticklabel_format(axis='x', useOffset=False, style='plain')
        ax.tick_params(length=0, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.029, .035, '各图横轴刻度不同。蓝色菱形与右侧数值为三次训练的平均值，粗体表示该指标最高均值。', color=muted)
    for ext, dpi in [('png', 150), ('pdf', 150)]:
        fig.savefig(ROOT / ('activation_comparison.'+ext), dpi=dpi, facecolor='white',
                    metadata={'Title': '裁决器激活函数消融', 'Creator': 'plot.py / results.csv / Matplotlib '+mpl.__version__})
    plt.close(fig)
