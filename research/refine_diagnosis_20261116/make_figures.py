"""Scientific plots from the recovered counts; no invented point-cloud cases."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
HERE=Path(__file__).resolve().parent
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
def read(f):
    with (HERE/f).open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
rows=read('历史二判_修改去向.csv')
fig,axs=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
x=np.arange(3);width=.35
for i,(q,c) in enumerate(zip(rows,['#2764A5','#BE4552'])):
    vals=[int(q[k]) for k in ['wrong_to_right','right_to_wrong','wrong_to_wrong_changed']]
    bars=axs[0].bar(x+(i-.5)*width,vals,width,label=q['run'],color=c)
    axs[0].bar_label(bars,fmt='%d',fontsize=9,padding=3)
axs[0].set_xticks(x,['wrong → right','right → wrong','wrong → another wrong'])
axs[0].set_ylabel('points');axs[0].set_title('修改标签的去向（旧test强制覆盖）',fontproperties=font)
axs[0].legend(fontsize=8);axs[0].set_ylim(0,195000)
for i,(q,c) in enumerate(zip(rows,['#2764A5','#BE4552'])):
    vals=[float(q[k]) for k in ['selected_wrong_repaired_pct','selected_correct_harmed_pct']]
    bars=axs[1].bar(np.arange(2)+(i-.5)*width,vals,width,color=c)
    axs[1].bar_label(bars,fmt='%.2f%%',padding=3)
axs[1].set_xticks([0,1],['选中错点被修正','选中正确点被改坏'],fontproperties=font)
axs[1].set_ylim(0,60);axs[1].set_ylabel('%')
axs[1].set_title('修正与伤害分别使用各自分母',fontproperties=font)
fig.savefig(HERE/'历史二判_修正与误改.png',dpi=180);plt.close(fig)
cats=read('历史二判_16类收益.csv')
fig,axs=plt.subplots(1,2,figsize=(12,6.5),constrained_layout=True)
for ax,q in zip(axs,rows):
    group=[c for c in cats if c['run']==q['run']]
    names=[c['category'] for c in group];values=[int(c['net_fixed']) for c in group]
    ax.barh(names,values,color=['#2764A5' if v>=0 else '#BE4552' for v in values])
    ax.axvline(0,color='#64748B',linewidth=.8);ax.invert_yaxis();ax.set_xlabel('wrong→right minus right→wrong (points)')
    ax.set_title(q['run'],fontsize=11)
fig.suptitle('16类净修正点数（两个横轴尺度独立，不等于mIoU）',fontproperties=font)
fig.savefig(HERE/'历史二判_16类净收益.png',dpi=180);plt.close(fig)
print('Saved two plots from recovered counts.')
