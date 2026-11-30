"""List widespread XYZ-to-normal regression cases and paired visualizations."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1];RESULTS=ROOT/'results/p3_20261029'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    out=RESULTS/'normal_regressions';out.mkdir(exist_ok=True)
    rows=read(RESULTS/'paired_objects.csv')
    for r in rows:
        r['right_to_wrong_fraction']=int(r['right_to_wrong'])/int(r['points'])
        r['net_added_errors']=int(r['right_to_wrong'])-int(r['wrong_to_right'])
    large=sorted([r for r in rows if r['right_to_wrong_fraction']>=.1 and r['net_added_errors']>0],key=lambda r:int(r['right_to_wrong']),reverse=True)
    drops=sorted([r for r in rows if float(r['delta_iou_pp'])<=-10],key=lambda r:(r['category'],float(r['delta_iou_pp'])))
    write(out/'all_miou_drops_at_least_10pp.csv',drops)
    lines=['# 全类别物体 mIoU 下降至少 10 个百分点：逐一看图清单','',
        f'共 {len(drops)} 个物体；按类别分组，类内下降最多优先。ID 可复制至查看器搜索。',
        '','本清单按物体 mIoU 降幅筛选，与“大范围净点错误增加”的 59 个案例清单不同。对→错点少的案例也保留，避免漏掉小部件严重退化。',
        '','对→错为 XYZ 正确、法向量模型错误；错→对为反向修正。每个物体 2048 点。两模型各自训练，差异不代表法向量的单一因果作用。','']
    for cat in sorted({r['category'] for r in drops}):
        group=[r for r in drops if r['category']==cat]
        lines += [f'## {cat}（{len(group)} 个）','','| 序号 | 完整物体 ID | XYZ mIoU | 法向量 mIoU | 下降 / 百分点 | 对→错点 | 错→对点 |',
                  '|---|---|---:|---:|---:|---:|---:|']
        for i,r in enumerate(group,1):
            lines.append(f'| {i} | `{r["object_id"]}` | {100*float(r["xyz_iou"]):.2f}% | {100*float(r["normal_iou"]):.2f}% | {-float(r["delta_iou_pp"]):.2f} | {r["right_to_wrong"]} | {r["wrong_to_right"]} |')
        lines.append('')
    (out/'全类别大幅下降_逐一查看清单.md').write_text('\n'.join(lines),encoding='utf-8')
    lamps=sorted([r for r in rows if r['category']=='Lamp'],key=lambda r:int(r['right_to_wrong']),reverse=True)
    write(out/'all_large_regressions.csv',large);write(out/'all_lamps.csv',lamps)
    category=[]
    for cat in sorted({r['category'] for r in rows}):
        g=[r for r in rows if r['category']==cat]
        category.append({'category':cat,'objects':len(g),'large_regressions':sum(r['category']==cat for r in large),
            'miou_degraded':sum(float(r['delta_iou_pp'])<0 for r in g),'miou_drop_at_least_10pp':sum(float(r['delta_iou_pp'])<=-10 for r in g)})
    write(out/'category_summary.csv',category)
    selected=[r for r in large if r['category']=='Lamp'][:5]+[r for r in large if r['category']!='Lamp'][:3]
    evaluations=json.loads((RESULTS/'comparison.json').read_text())['evaluations']
    dirs={name:Path(evaluations[name]['directory']) for name in ('XYZ','XYZ_normals')}
    manifests={name:{r['object_id']:r for r in read(path/'all_predictions/manifest.csv')} for name,path in dirs.items()}
    transitions=[];cases=[]
    for r in selected:
        data={}
        for name,path in dirs.items():
            with np.load(path/'all_predictions'/manifests[name][r['object_id']]['file']) as d:
                data[name]={k:d[k].copy() for k in ('points','truth','prediction')}
        a,b=data['XYZ'],data['XYZ_normals']
        assert np.array_equal(a['points'],b['points']) and np.array_equal(a['truth'],b['truth'])
        mask=(a['prediction']==a['truth'])&(b['prediction']!=a['truth'])
        assert int(mask.sum())==int(r['right_to_wrong'])
        pairs,counts=np.unique(np.stack((a['truth'][mask],b['prediction'][mask]),axis=1),axis=0,return_counts=True)
        for i in np.argsort(counts)[::-1]:
            transitions.append({'object_id':r['object_id'],'category':r['category'],'gt_part':int(pairs[i,0]),'normal_wrong_part':int(pairs[i,1]),'right_to_wrong_points':int(counts[i])})
        cases.append((r,a,b,mask))
    write(out/'selected_cases.csv',selected);write(out/'selected_error_transitions.csv',transitions)
    for start in range(0,len(cases),2):
        groupcases=cases[start:start+2];fig,axes=plt.subplots(len(groupcases),4,figsize=(14,4*len(groupcases)),squeeze=False,constrained_layout=True)
        for (r,a,b,mask),axesrow in zip(groupcases,axes):
            points=a['points'];gt=a['truth'];palette=['#2563eb','#f97316','#16a34a','#a855f7','#e11d48','#94a3b8']
            colors={int(part):palette[i] for i,part in enumerate(np.unique(np.concatenate((gt,a['prediction'],b['prediction']))))}
            for ax,labels,title in zip(axesrow[:3],(gt,a['prediction'],b['prediction']),('GT','XYZ','XYZ+normals')):
                ax.scatter(points[:,0],points[:,1],c=[colors[int(p)] for p in labels],s=5,alpha=.65)
                ax.set_aspect('equal');ax.set_title(title)
            ax=axesrow[3];ax.scatter(points[:,0],points[:,1],c='#cbd5e1',s=4,alpha=.5)
            ax.scatter(points[mask,0],points[mask,1],c='#e11d48',s=6,alpha=.7);ax.set_aspect('equal');ax.set_title('XYZ correct -> normals wrong (red)')
            axesrow[0].set_title(f'{r["category"]} {r["object_id"].split("/")[-1][:12]}\nmIoU {float(r["xyz_iou"]):.2f} -> {float(r["normal_iou"]):.2f}')
        fig.suptitle('Paired regression examples; same XYZ and GT, sampled point counts include duplicates')
        fig.savefig(out/f'cases_{start//2+1}.png',dpi=130);plt.close(fig)
    print('Large regressions:',len(large));print([r for r in category if r['large_regressions']])
    print('Selected transitions:',transitions)


if __name__=='__main__':main()
