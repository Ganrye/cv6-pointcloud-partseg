"""Build a portable P2 figure package from frozen logs and saved predictions.

No training or inference is performed. Existing experiment artifacts are read only.
"""
import csv
import os
import hashlib
import html
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'deliverables/P2_figures_20261028'
COLORS = ['#0072B2', '#D55E00']
PART_COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#F0E442']
CATEGORY_CN = dict(zip(
    ['Airplane','Bag','Cap','Car','Chair','Earphone','Guitar','Knife','Lamp','Laptop','Motorbike','Mug','Pistol','Rocket','Skateboard','Table'],
    ['飞机','包','帽子','汽车','椅子','耳机','吉他','刀','灯','笔记本电脑','摩托车','杯子','手枪','火箭','滑板','桌子']))
MODELS = [
    ('XYZ', 'A_xyz_seed42_20261026', '20261028T103118285095Z_8aeede', 133),
    ('XYZ＋法向量', 'B_normal_seed42_20261026', '20261028T103249925183Z_ce9ea2', 123),
]
FONT = Path(os.environ.get('WINDIR', '')) / 'Fonts/msyh.ttc'
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({'font.size':10, 'axes.titlesize':12, 'axes.labelsize':10,
                     'axes.unicode_minus':False, 'pdf.fonttype':42, 'ps.fonttype':42,
                     'svg.fonttype':'path', 'axes.spines.top':False, 'axes.spines.right':False,
                     'legend.frameon':False, 'savefig.facecolor':'white'})
SOURCES = {}
OUTPUTS = []


def read_source(path):
    path = Path(path)
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return raw.decode('utf-8-sig')


def finish(fig, relative, vector=True):
    target = OUT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    extensions = ['png', 'pdf', 'svg'] if vector else ['png']
    for ext in extensions:
        path = target.with_suffix('.' + ext)
        fig.savefig(path, dpi=210 if vector else 180, bbox_inches='tight')
        OUTPUTS.append(path.relative_to(OUT).as_posix())


def style(ax, ylabel, percent=False):
    ax.set(xlabel='训练轮次（epoch）', ylabel=ylabel, xlim=(1,200))
    ax.set_xticks([1,40,80,120,160,200])
    ax.grid(alpha=.18)
    if percent:
        ax.set_ylim(0,100)


def load_data():
    loaded = []
    for label, name, runid, best_epoch in MODELS:
        experiment = ROOT / 'log/part_seg' / name
        eval_dir = experiment / 'evaluations' / runid
        rows = list(csv.DictReader(read_source(experiment/'metrics.csv').splitlines()))
        assert [int(r['epoch']) for r in rows] == list(range(1,201))
        fields = ['epoch','learning_rate','train_loss','val_loss','train_accuracy','val_accuracy','val_class_miou','val_instance_miou']
        arrays = {k:np.array([float(r[k]) for r in rows]) for k in fields}
        assert all(np.isfinite(v).all() for v in arrays.values())
        assert int(arrays['epoch'][np.argmax(arrays['val_instance_miou'])]) == best_epoch
        metrics = json.loads(read_source(eval_dir/'metrics.json'))
        config = json.loads(read_source(eval_dir/'config.json'))
        shapes = list(csv.DictReader(read_source(eval_dir/'per_shape.csv').splitlines()))
        payload = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', read_source(eval_dir/'report.html'), re.S).group(1))
        assert metrics['objects']==2874 and len(shapes)==2874 and len(metrics['categories'])==16
        assert metrics['checkpoint_epoch']==best_epoch and config['status']=='completed'
        assert config['args']['num_votes']==1 and config['args']['eval_seed']==42
        assert len(payload['samples'])==16
        samples = {}
        for s in payload['samples']:
            path = eval_dir / s['npz']
            SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as z:
                samples[s['category']] = {**s, **{k:z[k].copy() for k in z.files}}
        loaded.append(dict(label=label, name=name, eval_dir=eval_dir, best_epoch=best_epoch,
                           rows=rows, arrays=arrays, metrics=metrics, shapes=shapes, samples=samples, config=config))
    a,b = loaded
    assert a['config']['eval_sampling']==b['config']['eval_sampling']
    assert [s['object_id'] for s in a['shapes']]==[s['object_id'] for s in b['shapes']]
    for cat in a['samples']:
        sa,sb = a['samples'][cat],b['samples'][cat]
        assert sa['object_id']==sb['object_id']
        assert np.array_equal(sa['points'],sb['points']) and np.array_equal(sa['truth'],sb['truth'])
    return loaded


def training_figures(data):
    for i,d in enumerate(data):
        r=d['arrays']; x=r['epoch']
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        ax=axes[0,0]
        ax.plot(x,r['train_loss'],color=COLORS[0],label='训练集')
        ax.plot(x,r['val_loss'],color=COLORS[1],label='验证集')
        style(ax,'总损失'); ax.set_title('损失'); ax.legend()
        ax=axes[0,1]
        ax.plot(x,100*r['train_accuracy'],color=COLORS[0],label='训练集')
        ax.plot(x,100*r['val_accuracy'],color=COLORS[1],label='验证集')
        style(ax,'点准确率（%）',True); ax.set_title('点准确率'); ax.legend()
        ax=axes[1,0]
        ax.plot(x,100*r['val_instance_miou'],color=COLORS[0],label='Instance mIoU')
        ax.plot(x,100*r['val_class_miou'],color=COLORS[1],label='Class mIoU')
        best=d['best_epoch']; score=r['val_instance_miou'][best-1]*100
        ax.scatter(best,score,c='black',s=35,zorder=5)
        ax.annotate(f'最佳：{score:.2f}% · 第 {best} 轮',xy=(best,score),xytext=(7,22),textcoords='offset points',fontsize=9,
                    arrowprops={'arrowstyle':'-','color':'#555'})
        style(ax,'验证集 mIoU（%）',True); ax.set_title('验证指标与最佳检查点'); ax.legend(loc='lower right')
        ax=axes[1,1]; ax.step(x,r['learning_rate'],where='post',color=COLORS[0]); ax.set_yscale('log')
        style(ax,'学习率'); ax.set_title('学习率计划')
        fig.suptitle(f'{d["label"]}｜完整训练记录：第 1–200 轮\n合并所有续训会话；每轮原始值，未经平滑',fontsize=15)
        finish(fig,f'charts/0{i+1}_training_{"xyz" if i==0 else "normals"}'); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,key,title,pct in zip(axes.flat,
            ['val_instance_miou','val_class_miou','train_loss','val_loss'],
            ['验证集 Instance mIoU','验证集 Class mIoU','训练集损失','验证集损失'],[True,True,False,False]):
        for d,color in zip(data,COLORS):
            r=d['arrays']; ax.plot(r['epoch'],r[key]*(100 if pct else 1),color=color,label=d['label'],linewidth=1.3)
            if key=='val_instance_miou':
                e=d['best_epoch']; ax.scatter(e,r[key][e-1]*100,color=color,s=40,edgecolor='white',zorder=4)
        style(ax,'mIoU（%）' if pct else '损失',pct); ax.set_title(title); ax.legend()
    fig.suptitle('XYZ 与法向量输入｜完整 200 轮训练对照\n同一训练种子 42；同一验证协议；原始逐轮值',fontsize=15)
    finish(fig,'charts/03_training_comparison'); plt.close(fig)


def test_figures(data):
    keys=['accuracy','class_miou','instance_miou']; names=['点准确率','Class mIoU','Instance mIoU']
    fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained'); y=np.arange(3); width=.34
    for i,(d,color) in enumerate(zip(data,COLORS)):
        v=np.array([d['metrics'][k]*100 for k in keys]); bars=ax.bar(y+(i-.5)*width,v,width,color=color,label=d['label'])
        ax.bar_label(bars,labels=[f'{value:.2f}%' for value in v],padding=4,fontsize=11)
    ax.set(xticks=y,xticklabels=names,ylabel='测试集指标（%）',ylim=(0,105))
    ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True); ax.legend(loc='lower left')
    fig.suptitle('完整测试集表现｜2874 个物体\n验证集选择最佳检查点；2048 点 / 物体；单次推理；单训练种子',fontsize=14)
    finish(fig,'charts/04_test_metrics'); plt.close(fig)
    cats=sorted(data[0]['metrics']['categories']); y=np.arange(len(cats))
    v=[np.array([d['metrics']['categories'][c]['iou']*100 for c in cats]) for d in data]; delta=v[1]-v[0]
    labels=[f'{CATEGORY_CN[c]} {c}  (n={data[0]["metrics"]["categories"][c]["count"]})' for c in cats]
    fig,axes=plt.subplots(1,2,figsize=(15,9),gridspec_kw={'width_ratios':[2.1,1]},layout='constrained')
    ax=axes[0]
    for i,(d,color) in enumerate(zip(data,COLORS)):
        bars=ax.barh(y+(i-.5)*.34,v[i],height=.32,color=color,label=d['label'])
        ax.bar_label(bars,labels=[f'{x:.1f}' for x in v[i]],padding=3,fontsize=8)
    ax.set(yticks=y,yticklabels=labels,xlim=(0,105),xlabel='类别平均物体 IoU（%）')
    ax.invert_yaxis(); ax.grid(axis='x',alpha=.15); ax.legend(loc='lower right')
    ax=axes[1]; bars=ax.barh(y,delta,color=[COLORS[0] if z>=0 else COLORS[1] for z in delta],height=.6)
    for bar,z in zip(bars,delta):
        ax.text(z+(.14 if z>=0 else -.14),bar.get_y()+bar.get_height()/2,f'{z:+.2f}',va='center',ha='left' if z>=0 else 'right',fontsize=10)
    ax.set(yticks=y,yticklabels=[],xlim=(-2,11),xlabel='法向量组 − XYZ（百分点）'); ax.invert_yaxis(); ax.axvline(0,c='#555',lw=.8); ax.grid(axis='x',alpha=.15)
    fig.suptitle('16 类物体测试 IoU 与增益\n括号为测试样本数；每组仅一个训练种子，小样本类别增益需谨慎解释',fontsize=14)
    finish(fig,'charts/05_test_categories'); plt.close(fig)
    a=np.array([float(s['iou'])*100 for s in data[0]['shapes']]); b=np.array([float(s['iou'])*100 for s in data[1]['shapes']])
    assert abs(float((b-a).mean())-(data[1]['metrics']['instance_miou']-data[0]['metrics']['instance_miou'])*100)<1e-10
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    ax=axes[0]; ax.scatter(a,b,s=9,alpha=.25,color=COLORS[0],rasterized=True); ax.plot([0,100],[0,100],ls='--',color='#555',lw=1)
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='XYZ：物体 IoU（%）',ylabel='法向量：物体 IoU（%）',title='2874 个物体逐一配对'); ax.set_aspect('equal'); ax.grid(alpha=.15)
    ax=axes[1]; ax.hist(b-a,bins=np.linspace(-100,100,51),color=COLORS[0],edgecolor='white')
    ax.axvline(0,color='#555',ls='--',lw=1); ax.axvline((b-a).mean(),color=COLORS[1],lw=1.5,label=f'均值 {(b-a).mean():+.2f} 个百分点')
    ax.set(xlabel='法向量组 − XYZ：物体 IoU 差值（百分点）',ylabel='物体数',title='逐物体增益分布'); ax.legend(); ax.grid(axis='y',alpha=.15)
    fig.suptitle('整体提高不代表每个物体都提高｜同一测试集、同一采样协议',fontsize=14)
    finish(fig,'charts/06_test_object_distribution'); plt.close(fig)
    return cats,delta


def projection(points, azimuth, elevation):
    # Orthographic camera, keeping exactly the same camera and bounds for A/B.
    az,el=np.deg2rad([azimuth,elevation]); center=(points.min(0)+points.max(0))/2
    p=points-center; right=np.array([-np.sin(az),np.cos(az),0.])
    up=np.array([-np.sin(el)*np.cos(az),-np.sin(el)*np.sin(az),np.cos(el)])
    forward=np.cross(right,up); z=p@forward
    return np.column_stack((p@right,p@up)),np.argsort(z)


def draw_cloud(ax, points, truth, labels, parts, camera, errors=False, size=4):
    xy,order=projection(points,*camera)
    if errors:
        colors=np.where(truth==labels,'#C7CED5','#D55E00')
        # Draw incorrect points last so they remain visible at the projected boundary.
        order=np.concatenate((order[truth[order]==labels[order]],order[truth[order]!=labels[order]]))
    else:
        palette={p:PART_COLORS[i%len(PART_COLORS)] for i,p in enumerate(parts)}
        colors=np.array([palette[int(k)] for k in labels])
    ax.scatter(xy[order,0],xy[order,1],c=colors[order],s=size,linewidths=0,rasterized=True)
    lo=xy.min(0); hi=xy.max(0); span=max(float(np.max(hi-lo)),.001)
    pad=span*.07
    ax.set_xlim(lo[0]-pad,hi[0]+pad); ax.set_ylim(lo[1]-pad,hi[1]+pad)
    ax.set_aspect('equal',adjustable='box'); ax.set_axis_off()


def segmentation_figures(data,cats):
    cases=[]; (OUT/'segmentation').mkdir(exist_ok=True)
    cameras=[(-65,25),(25,25)]
    with PdfPages(OUT/'segmentation/全部16类_分割对比.pdf') as pdf:
        for cat in cats:
            a,b=[d['samples'][cat] for d in data]
            fig,axes=plt.subplots(2,5,figsize=(16,6.5),layout='constrained')
            columns=[('真实标签',a['truth'],False),
                     (f'XYZ 预测\nIoU {a["iou"]*100:.2f}% · 准确率 {a["accuracy"]*100:.2f}%',a['prediction'],False),
                     (f'法向量组预测\nIoU {b["iou"]*100:.2f}% · 准确率 {b["accuracy"]*100:.2f}%',b['prediction'],False),
                     (f'XYZ 错误点\n{int((a["truth"]!=a["prediction"]).sum())} / 2048',a['prediction'],True),
                     (f'法向量组错误点\n{int((b["truth"]!=b["prediction"]).sum())} / 2048',b['prediction'],True)]
            for row,camera in enumerate(cameras):
                for j,(title,labels,errors) in enumerate(columns):
                    ax=axes[row,j]; draw_cloud(ax,a['points'],a['truth'],labels,a['parts'],camera,errors,size=4)
                    if row==0: ax.set_title(title,fontsize=11,pad=9)
                    if j==0: ax.text(-.03,.5,f'视角 {row+1}',transform=ax.transAxes,rotation=90,va='center',ha='right',fontsize=10)
            handles=[Line2D([],[],marker='o',ls='',color=PART_COLORS[i],label=f'Part {p}') for i,p in enumerate(a['parts'])]
            handles += [Line2D([],[],marker='o',ls='',color='#C7CED5',label='正确点'),Line2D([],[],marker='o',ls='',color='#D55E00',label='错误点')]
            fig.legend(handles=handles,loc='outside lower center',ncol=len(handles),fontsize=10)
            fig.suptitle(f'{CATEGORY_CN[cat]} {cat}｜同一物体、同一 2048 个采样点、相同相机\n{a["object_id"]} · 测试前按类别选定的样本',fontsize=13)
            finish(fig,f'segmentation/{cat}_comparison',vector=False); pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)
            cases.append({'category':cat,'category_cn':CATEGORY_CN[cat],'object_id':a['object_id'],
                          'xyz_iou':a['iou'],'normal_iou':b['iou'],'delta_pp':(b['iou']-a['iou'])*100,
                          'image':f'segmentation/{cat}_comparison.png'})
            print('case',cat,flush=True)
    OUTPUTS.append('segmentation/全部16类_分割对比.pdf')
    # Four pages with four categories each; every category appears, regardless of gain.
    with PdfPages(OUT/'segmentation/16类总览_四页.pdf') as pdf:
        for page in range(4):
            fig,axes=plt.subplots(4,3,figsize=(11.7,12),layout='constrained')
            for row,cat in enumerate(cats[page*4:page*4+4]):
                a,b=[d['samples'][cat] for d in data]
                for j,(labels,title) in enumerate([(a['truth'],'真实标签'),(a['prediction'],f'XYZ · IoU {a["iou"]*100:.1f}%'),(b['prediction'],f'法向量 · IoU {b["iou"]*100:.1f}%')]):
                    ax=axes[row,j]; draw_cloud(ax,a['points'],a['truth'],labels,a['parts'],cameras[0],size=3)
                    ax.set_title(f'{CATEGORY_CN[cat]} {cat}\n{title}',fontsize=10)
            fig.suptitle(f'16 类预选物体分割总览｜第 {page+1}/4 页\n不同颜色表示不同部件标签；各列使用同一采样点与相机',fontsize=14)
            finish(fig,f'segmentation/overview_{page+1:02d}',vector=False); pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)
    OUTPUTS.append('segmentation/16类总览_四页.pdf')
    return cases


def package(data,cases,cats,delta):
    for d,folder in zip(data,['XYZ','XYZ_normals']):
        dest=OUT/'interactive'/folder
        shutil.copytree(d['eval_dir'],dest,dirs_exist_ok=True)
        archive=OUT/'source_data'/folder; archive.mkdir(parents=True,exist_ok=True)
        for filename in ['metrics.csv','metrics.jsonl']:
            shutil.copy2(ROOT/'log/part_seg'/d['name']/filename,archive/filename)
        for filename in ['metrics.json','per_category.csv','per_shape.csv','config.json']:
            shutil.copy2(d['eval_dir']/filename,archive/('test_'+filename))
    with (OUT/'source_data/visualized_objects.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    notes=['# P2 图表与分割效果包','','## 测试结果','','| 输入 | 点准确率 | Class mIoU | Instance mIoU | 最佳轮次 |','|---|---:|---:|---:|---:|']
    for d in data:
        m=d['metrics']; notes.append(f'| {d["label"]} | {100*m["accuracy"]:.2f}% | {100*m["class_miou"]:.2f}% | {100*m["instance_miou"]:.2f}% | {d["best_epoch"]} |')
    notes += ['', '## 使用方法','','打开 `index.html` 浏览所有图表与样本。`charts` 下的 PNG 适合 PPT，PDF/SVG 适合论文排版。`segmentation` 下包含 16 类物体各自的五列双视角对比图及合集 PDF。`interactive` 下两个 report.html 支持旋转缩放，文件夹整体复制即可使用。','','## 图表说明与实验边界','','- 完整读取两组 metrics.csv，各 200 条记录；横轴为真实轮次 1–200，合并了所有续训会话。','- 曲线均为每轮原始记录，未做平滑、插值或删除异常轮次。','- 训练点准确率是 50 部件直接 argmax；验证/测试点准确率按已知物体类别约束合法部件。曲线两者口径并非完全相同。','- 最佳检查点由验证 Instance mIoU 选择；测试结果不参与选择轮次。训练种子 42，每组仅一组训练；后续可增加训练种子重复实验。','- 测试 2874 个物体、16 类，每物体采样 2048 点，eval_seed=42，num_votes=1。','- 分割图使用测试前已选定的每类一个物体，不按效果筛选。两组物体、采样坐标和真实标签完全一致。','- 部件颜色只表示 Part 标签；Part 编号对应数据集标签。IoU 与点准确率是不同指标。','- 双视角图为三维采样坐标的正交投影；同一行所有列的相机与坐标范围相同。错误图橙色为预测错误，灰色为正确。','- 单个可视化物体用于观察具体预测；16 个展示物体不用于计算总体成绩。','- 类别增益较大的 Bag (n=14)、Rocket (n=12) 测试样本较少；Table、Motorbike 的类别均值略降。','- 保留测试原始记录、预测 NPZ 及 SHA256 来源索引。本次绘图没有重新训练或执行推理。','','## 图表清单','','1. 01 / 02：两组分别的完整训练曲线。','2. 03：两组训练与验证对照。','3. 04：测试总体指标。','4. 05：16 类 IoU 与增益，附样本数。','5. 06：2874 个物体配对散点图及增益分布。','','可复现入口：`python tools/build_p2_figures.py`。']
    (OUT/'README.md').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    chart_titles=['XYZ：完整训练曲线','XYZ＋法向量：完整训练曲线','两组完整训练对照','测试总体指标','16 类 IoU 与增益','逐物体 IoU 与增益分布']
    charts=sorted((OUT/'charts').glob('*.png'))
    chart_cards=''.join(f'<section><h2>{title}</h2><a href="charts/{p.stem}.pdf">PDF</a> · <a href="charts/{p.stem}.svg">SVG</a><a href="charts/{p.name}"><img loading="lazy" src="charts/{p.name}" alt="{title}"></a></section>' for p,title in zip(charts,chart_titles))
    case_cards=''.join(f'<section class="case" data-category="{s["category"]}"><h2>{s["category_cn"]} {s["category"]} <small>此物体 IoU：XYZ {s["xyz_iou"]*100:.2f}% → 法向量 {s["normal_iou"]*100:.2f}%（{s["delta_pp"]:+.2f} 个百分点）</small></h2><a href="{s["image"]}"><img loading="lazy" src="{s["image"]}" alt="{s["category"]} 两组分割对照"></a></section>' for s in cases)
    rows=''.join(f'<tr><td>{d["label"]}</td><td>{100*d["metrics"]["accuracy"]:.2f}%</td><td>{100*d["metrics"]["class_miou"]:.2f}%</td><td>{100*d["metrics"]["instance_miou"]:.2f}%</td><td>{d["best_epoch"]}</td></tr>' for d in data)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P2 完整图表与分割效果</title><style>body{font:16px system-ui,"Microsoft YaHei",sans-serif;background:#f3f6fa;color:#172b3b;margin:0}main{max-width:1280px;margin:auto;padding:30px}h1{font-size:30px}h2{font-size:21px}p,li{line-height:1.8}section,.intro{background:white;border:1px solid #dbe4ec;border-radius:10px;padding:22px;margin:22px 0}img{width:100%;height:auto;display:block;margin-top:14px}a{color:#0072b2}small{font-size:14px;color:#526171;display:block;margin-top:8px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:12px;border-bottom:1px solid #dbe4ec}select{padding:10px;font:inherit}nav{display:flex;gap:18px;flex-wrap:wrap}footer{color:#526171}</style><main><h1>P2｜完整图表与分割效果</h1><div class="intro"><p>两组各训练 200 轮，以验证 Instance mIoU 选择最佳权重，再评测独立测试集。下面的测试结果来自 2874 个物体，2048 点 / 物体，单次推理；每组训练种子均为 42。</p><table><tr><th>输入</th><th>点准确率</th><th>Class mIoU</th><th>Instance mIoU</th><th>最佳轮次</th></tr>__ROWS__</table><p>单训练种子的实验观察，不能据此认定统计显著。分割展示物体在测试前已选定，不按预测效果筛选。</p><nav><a href="#charts">完整图表</a><a href="#samples">分割效果</a><a href="interactive/XYZ/report.html">XYZ 交互报告</a><a href="interactive/XYZ_normals/report.html">法向量组交互报告</a><a href="segmentation/全部16类_分割对比.pdf">16 类对比合集 PDF</a><a href="segmentation/16类总览_四页.pdf">四页总览 PDF</a><a href="README.md">图表说明</a></nav></div><h1 id="charts">完整训练与测试图表</h1><p>均使用原始记录，未平滑。训练与验证点准确率的合法部件约束不同，详见说明。</p>__CHARTS__<h1 id="samples">16 类物体：真实标签、两组预测及错误点</h1><p>每类一个预先选定的物体；单个物体表现不代表整个类别。每行统一视角和范围，橙色标出错误点。</p><label>筛选类别 <select id="filter"><option value="all">全部 16 类</option>__OPTIONS__</select></label>__CASES__<footer>图像源自真实测试预测。原始指标与样本列表见 source_data；SHA256 索引见 manifest.json。</footer></main><script>document.getElementById('filter').addEventListener('change',e=>document.querySelectorAll('.case').forEach(x=>x.hidden=e.target.value!=='all'&&x.dataset.category!==e.target.value));</script></html>'''
    page=page.replace('__ROWS__',rows).replace('__CHARTS__',chart_cards).replace('__CASES__',case_cards).replace('__OPTIONS__',''.join(f'<option value="{c}">{CATEGORY_CN[c]} {c}</option>' for c in cats))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    manifest={'source_sha256':SOURCES,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'training_epochs':[200,200],'curves_smoothed':False,'selection':'16 objects selected before inference, one per category',
              'visualization_cameras_degrees':[[-65,25],[25,25]],'outputs':OUTPUTS,'cases':cases}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')


def verify():
    pngs=list(OUT.rglob('*.png'))
    for p in pngs:
        with Image.open(p) as im: im.verify()
    assert len(list((OUT/'charts').glob('*.png')))==6
    assert len(list((OUT/'segmentation').glob('*_comparison.png')))==16
    for key,digest in SOURCES.items():
        assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==digest, f'Source modified: {key}'
    page=(OUT/'index.html').read_text(encoding='utf-8')
    for ref in re.findall(r'(?:href|src)="([^"]+)"',page):
        if not ref.startswith('#'): assert (OUT/ref).exists(),ref
    print('VERIFIED',len(pngs),'readable PNGs; 200 epochs per group; source hashes unchanged; gallery links present',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=load_data(); print('validated all source records',flush=True)
    training_figures(data); print('training figures ready',flush=True)
    cats,delta=test_figures(data); print('test figures ready',flush=True)
    cases=segmentation_figures(data,cats)
    package(data,cases,cats,delta); verify()
    print('OUTPUT',OUT,flush=True)


if __name__=='__main__':
    main()
