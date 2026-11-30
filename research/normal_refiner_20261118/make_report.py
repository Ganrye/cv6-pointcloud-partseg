"""Paired four-group comparison; actual predictions, fixed seed42 and fixed filter."""
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
XYZ=ROOT.parent/'light_refiner_20261118'
MULTI=ROOT.parent/'light_refiner_multiseed_20261118'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
GROUPS=['XYZ','XYZ+B','XYZ+N','XYZ+N+B']
COLORS=['#94a3b8','#258b9b','#b69b56','#7656a8']

def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def corrected(root,first):
    folder=root/'feature_cache/test'
    idx=np.load(folder/'candidate_idx.npy',mmap_mode='r');prob=np.load(folder/'prob.npy',mmap_mode='r')
    prediction=(MULTI if root==XYZ else root)/'predictions/test_seed_42.npz'
    with np.load(prediction) as a:q=a['proposal'];conf=a['confidence'];assert np.array_equal(a['ids'],np.arange(len(first)))
    result=np.array(first)
    for i in range(len(first)):
        candidates=idx[i].astype(int);accept=conf[i]>=prob[i,candidates].max(-1)
        result[i,candidates[accept]]=q[i,accept]
    return result

def main():
    assert json.loads((ROOT/'verification.json').read_text(encoding='utf-8'))['all_passed']
    normal=read(ROOT/'evaluation_summary.csv');old=read(XYZ/'evaluation_summary.csv')
    summaries=[]
    for split in ['development','audit','test']:
        if split!='development':
            for group,variant,policy in [('XYZ','XYZ','keep'),('XYZ+B','B_final','confidence')]:
                row=next(r for r in old if r['split']==split and r['variant']==variant and r['policy']==policy)
                summaries.append(dict(group=group,**{k:v for k,v in row.items() if k not in ['variant','parameters','selected_epoch','evaluation_seconds']}))
        for group,s,policy in [('XYZ+N',-1,'keep'),('XYZ+N+B',42,'confidence'),('XYZ+N+B_raw',42,'raw')]:
            row=next(r for r in normal if r['split']==split and int(r['seed'])==s and r['policy']==policy)
            summaries.append(dict(group=group,**{k:v for k,v in row.items() if k!='seed'}))
    # Normalize headers because the two historical tables have different diagnostic extras.
    shared=[k for k in summaries[0] if all(k in r for r in summaries)]
    write_csv(ROOT/'four_group_summary.csv',[{k:r[k] for k in shared} for r in summaries])
    lookup={(r['split'],r['group']):r for r in summaries}
    category_rows=[]
    oldcats=read(XYZ/'evaluation_category.csv');newcats=read(ROOT/'evaluation_category.csv')
    for cat in sorted({r['category'] for r in newcats}):
        for group in GROUPS:
            if group.startswith('XYZ+N'):
                s,policy=(-1,'keep') if group=='XYZ+N' else (42,'confidence')
                row=next(r for r in newcats if r['split']=='test' and r['category']==cat and int(r['seed'])==s and r['policy']==policy)
                value=float(row['instance_miou']);count=int(row['objects'])
            else:
                variant,policy=('XYZ','keep') if group=='XYZ' else ('B_final','confidence')
                row=next(r for r in oldcats if r['split']=='test' and r['category']==cat and r['variant']==variant and r['policy']==policy)
                value=float(row['instance_miou']);count=int(row['objects'])
            category_rows.append(dict(category=cat,group=group,objects=count,instance_miou=value))
    write_csv(ROOT/'four_group_category.csv',category_rows)
    catindex={(r['category'],r['group']):r for r in category_rows}
    cache=ROOT/'feature_cache/test';meta=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    points=np.load(cache/'points.npy',mmap_mode='r');truth=np.load(cache/'truth.npy',mmap_mode='r');legal=np.load(cache/'allowed.npy',mmap_mode='r')
    first=np.load(XYZ/'feature_cache/test/first.npy',mmap_mode='r');norm=np.load(cache/'first.npy',mmap_mode='r')
    predictions={'XYZ':first,'XYZ+B':corrected(XYZ,first),'XYZ+N':norm,'XYZ+N+B':corrected(ROOT,norm)}
    parts=defaultdict(list);object_parts={};object_delta=[]
    for i,e in enumerate(meta['objects']):
        per_group={}
        for group,z in predictions.items():
            rows=[]
            for part in legal[i][legal[i]>=0]:
                target=truth[i]==part;pred=z[i]==part;n=int(target.sum());tp=int((target&pred).sum());fp=int((~target&pred).sum());union=n+fp
                item=dict(object_id=e['object_id'],category=e['category'],part=int(part),gt=n,tp=tp,fp=fp,iou=tp/union if union else 1.)
                parts[group,e['category'],int(part)].append(item);rows.append(item)
            per_group[group]=rows
        object_parts[i]=per_group
        before=np.mean([r['iou'] for r in per_group['XYZ+N']]);after=np.mean([r['iou'] for r in per_group['XYZ+N+B']])
        object_delta.append((i,e['category'],float(after-before)))
    part_summary=[]
    for (group,cat,part),rs in sorted(parts.items()):
        present=[r for r in rs if r['gt']>0];small=[r for r in rs if 0<r['gt']<=102]
        part_summary.append(dict(group=group,category=cat,part=part,objects=len(rs),present_instances=len(present),small_instances=len(small),
            all_mean_iou=np.mean([r['iou'] for r in rs]),present_mean_iou=np.mean([r['iou'] for r in present]) if present else '',
            small_mean_iou=np.mean([r['iou'] for r in small]) if small else '',gt_points=sum(r['gt'] for r in rs),tp=sum(r['tp'] for r in rs),fp=sum(r['fp'] for r in rs)))
    for group in GROUPS:
        instance=np.mean([np.mean([r['iou'] for r in per_group[group]]) for per_group in object_parts.values()])
        small=[r['iou'] for per_group in object_parts.values() for r in per_group[group] if 0<r['gt']<=102]
        assert abs(instance-float(lookup['test',group]['instance_miou']))<1e-12
        assert abs(np.mean(small)-float(lookup['test',group]['small_mean_iou']))<1e-12
    write_csv(ROOT/'four_group_category_part.csv',part_summary)
    chosen=[];used=set();pool=[];delta_lookup={i:d for i,c,d in object_delta}
    for i,e in enumerate(meta['objects']):
        p=points[i];az,el=np.deg2rad(25),np.deg2rad(12)
        u=p[:,0]*np.cos(az)+p[:,2]*np.sin(az);v=p[:,1]*np.cos(el)+(-p[:,0]*np.sin(az)+p[:,2]*np.cos(az))*np.sin(el)
        aspect=np.ptp(u)/max(np.ptp(v),1e-9)
        before={r['part']:r for r in object_parts[i]['XYZ+N']}
        for after in object_parts[i]['XYZ+N+B']:
            prior=before[after['part']]
            pool.append(dict(index=i,category=e['category'],part=after['part'],gt=after['gt'],
                before=prior,after=after,gain=after['iou']-prior['iou'],tp_gain=after['tp']-prior['tp'],aspect=aspect))
    for role,reason in [('lamp_gain','Lamp 真实部件改善例'),('lamp_harm','Lamp 真实部件退化例'),('small_gain','小部件恢复例'),('absent','GT 缺失标签误报例')]:
        available=[r for r in pool if r['index'] not in used and .3<=r['aspect']<=3.3]
        if role=='lamp_gain':available=[r for r in available if r['category']=='Lamp' and r['gt']>=20 and r['tp_gain']>=10];item=max(available,key=lambda r:r['gain'])
        elif role=='lamp_harm':available=[r for r in available if r['category']=='Lamp' and r['gt']>=20 and r['tp_gain']<=-10];item=min(available,key=lambda r:r['gain'])
        elif role=='small_gain':available=[r for r in available if 15<=r['gt']<=102 and r['tp_gain']>=8];item=max(available,key=lambda r:r['gain'])
        else:available=[r for r in available if r['gt']==0 and r['before']['fp']==0 and r['after']['fp']>0];item=max(available,key=lambda r:r['after']['fp'])
        i=item['index'];chosen.append((i,item['category'],delta_lookup[i],reason,item['part']));used.add(i)
    cases=[];(ROOT/'cases').mkdir(exist_ok=True)
    for j,(i,cat,delta,reason,part) in enumerate(chosen,1):
        rows=object_parts[i];before={r['part']:r for r in rows['XYZ+N']};after={r['part']:r for r in rows['XYZ+N+B']}
        point=points[i];az,el=np.deg2rad(25),np.deg2rad(12)
        u=point[:,0]*np.cos(az)+point[:,2]*np.sin(az);v=point[:,1]*np.cos(el)+(-point[:,0]*np.sin(az)+point[:,2]*np.cos(az))*np.sin(el)
        allowed=legal[i][legal[i]>=0];palette=dict(zip(allowed,['#2563eb','#f07d16','#16a563','#a855f7','#d82d51','#7891a9']))
        fig,axes=plt.subplots(2,5,figsize=(17,7),layout='constrained');target=truth[i]==part
        for k,(group,z) in enumerate([('GT',truth)]+list(predictions.items())):
            pred=z[i];axes[0,k].scatter(u,v,c=[palette[p] for p in pred],s=5,linewidths=0,alpha=.85);axes[0,k].set_title(group)
            ax=axes[1,k];ax.scatter(u,v,c='#d5dfe9',s=4,linewidths=0,alpha=.5)
            if group=='GT':ax.scatter(u[target],v[target],c='#ce5869',s=15,linewidths=0);ax.set_title(f'Part{part} GT\n{target.sum()} 点')
            else:
                tp=target&(pred==part);fn=target&(pred!=part);fp=~target&(pred==part)
                expected=next(r for r in rows[group] if r['part']==part);assert int(tp.sum())==expected['tp'] and int(fp.sum())==expected['fp']
                for mask,col in [(fn,'#e18a2f'),(fp,'#a445bd'),(tp,'#17977c')]:ax.scatter(u[mask],v[mask],c=col,s=14,linewidths=0)
                ax.set_title(f'正确 {tp.sum()}\n假阳性 {fp.sum()}',fontsize=10)
            axes[0,k].set_aspect('equal');ax.set_aspect('equal');axes[0,k].axis('off');ax.axis('off')
        handles=[Line2D([0],[0],marker='o',linestyle='',color=c,label=l) for c,l in [('#ce5869','GT 目标部件'),('#17977c','正确真点'),('#e18a2f','漏掉真点'),('#a445bd','误收其他点')]]
        fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle(f'{cat} Part{part}｜{reason}｜物体 mIoU 变化 {delta*100:+.2f} 个百分点',fontsize=13)
        file=f'cases/{j:02d}_{cat}_Part{part}.png';fig.savefig(ROOT/file,dpi=155);plt.close(fig)
        cases.append(dict(object_id=meta['objects'][i]['object_id'],category=cat,part=part,reason=reason,delta=delta,file=file,
            posthoc_selection=True,gt=int(target.sum()),groups={g:next(r for r in rows[g] if r['part']==part) for g in GROUPS}))
    (ROOT/'selected_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    metric=['instance_miou','class_miou','small_mean_iou'];names=['Instance mIoU','Class mIoU','GT 存在小部件 IoU']
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
    for ax,k,name in zip(axes,metric,names):
        values=[float(lookup['test',g][k])*100 for g in GROUPS]
        ax.plot(range(4),values,color='#d3dce5',zorder=1)
        ax.scatter(range(4),values,c=COLORS,s=65,zorder=2)
        for j,y in enumerate(values):ax.annotate(f'{y:.2f}',(j,y),xytext=(0,9),textcoords='offset points',ha='center')
        spread=max(values)-min(values);pad=max(.3,spread*.3);ax.set_ylim(min(values)-pad,max(values)+pad)
        ax.set_xlim(-.3,3.3)
        ax.set_xticks(range(4),['XYZ','XYZ+B','XYZ+N','XYZ+N+B'],rotation=18);ax.set_ylabel('%');ax.set_title(name);ax.grid(alpha=.2)
    fig.suptitle('相同测试物体、相同采样点；B 固定 24 轮、种子 42、置信度筛选')
    fig.savefig(ROOT/'01_四组结果.png',dpi=180);plt.close(fig)
    catnames=sorted({r['category'] for r in category_rows});fig,ax=plt.subplots(figsize=(9,7),layout='constrained');y=np.arange(16)
    xyzdelta=[100*(catindex[c,'XYZ+B']['instance_miou']-catindex[c,'XYZ']['instance_miou']) for c in catnames]
    normaldelta=[100*(catindex[c,'XYZ+N+B']['instance_miou']-catindex[c,'XYZ+N']['instance_miou']) for c in catnames]
    ax.barh(y-.18,xyzdelta,height=.34,color=COLORS[1],label='XYZ 上加 B');ax.barh(y+.18,normaldelta,height=.34,color=COLORS[3],label='法向量上加 B')
    ax.set_yticks(y,catnames);ax.invert_yaxis();ax.axvline(0,color='#68768a',lw=1);ax.set_xlabel('相对各自原模型的类别 mIoU 变化（百分点）');ax.legend();ax.set_title('B 纠错在两种骨干上的作用');fig.savefig(ROOT/'02_类别提升对照.png',dpi=180);plt.close(fig)
    baseline=lookup['test','XYZ+N'];refined=lookup['test','XYZ+N+B'];raw=lookup['test','XYZ+N+B_raw']
    instance_gain=(float(refined['instance_miou'])-float(baseline['instance_miou']))*100
    small_gain=(float(refined['small_mean_iou'])-float(baseline['small_mean_iou']))*100
    lines=['# 法向量骨干上的 B 版纠错试验（2026-11-18）','',
        f'在同一份 2,874 个测试物体上，XYZ＋法向量原模型加 B 纠错及固定置信度筛选后，Instance mIoU 变化 **{instance_gain:+.2f} 个百分点**，小部件平均 IoU 变化 **{small_gain:+.2f} 个百分点**。本轮只训练种子 42，不代表已经完成法向量组的多种子复现。','',
        '## 四组对照','',
        table(['方法','Instance mIoU','Class mIoU','小部件平均 IoU'],[[g]+[f'{float(lookup["test",g][k])*100:.2f}%' for k in metric] for g in GROUPS]),'',
        'N 表示原数据中已有的法向量。两种 B 均为固定第 24 轮、种子 42，使用各自骨干的概率选择低置信度点，并采用同一个置信度接受规则；XYZ+B 复用上一轮结果。','',
        '这次观测到 B 的收益可以与法向量模型叠加，但整体收益小于在 XYZ 上的那一轮。它提示两者可能有部分重叠，也可能受各自错误分布和候选点差异影响；本实验不能区分这些原因。','',
        '![四组结果](01_四组结果.png)','',
        '## 直接覆盖与筛选的区别','',
        table(['法向量组方法','Instance mIoU','Class mIoU','小部件 IoU','错改对','对改错'],[[label]+[f'{float(r[k])*100:.2f}%' for k in metric]+[r['wrong_to_right'],r['right_to_wrong']] for label,r in [('原模型',baseline),('B 直接覆盖',raw),('B 固定置信度筛选',refined)]]),'',
        '筛选条件固定为新答案的合法标签最高概率不低于原答案。不同模型的概率未必天然可比；这里保留直接覆盖结果，作为筛选是否有用的同条件对照，没有为法向量组重新调阈值。','',
        '## 16 类的变化','',
        table(['类别','物体数','XYZ','XYZ+B','XYZ+N','XYZ+N+B','B 在法向量组的变化'],[[c,catindex[c,'XYZ']['objects']]+[f'{catindex[c,g]["instance_miou"]*100:.2f}%' for g in GROUPS]+[f'{normaldelta[j]:+.2f}'] for j,c in enumerate(catnames)]),'',
        '![类别变化](02_类别提升对照.png)','',
        f'法向量组中有 {sum(x>0 for x in normaldelta)}/16 类提升，其余类别下降。Lamp 类均值提升不代表每个灯具都会改善，下面同时展示恢复与退化案例。','',
        '## 小部件恢复及误报代价','',
        table(['指标','法向量原模型','法向量+B筛选'],[[name,baseline[k],refined[k]] for k,name in [('small_instances','GT 存在小部件实例数'),('small_gt_points','小部件 GT 点数'),('small_wrong_to_right','修正原错小部件点'),('small_right_to_wrong','误改原对小部件点'),('small_fp','小部件标签假阳性'),('small_added_fp','新加小部件标签假阳性'),('small_removed_fp','清除小部件标签假阳性'),('initial_wholly_missed_small','原模型整块漏检的小部件'),('wholly_missed_small_any_recovered','整块漏检中恢复至少一点'),('wholly_missed_small_half_recovered','整块漏检中恢复至少一半'),('new_absent_part_activations','新增 GT 缺失标签预测')]]),'',
        '小部件指在该物体 2,048 个采样点中 GT 占 1–102 个点的部件。整块漏检指对应 GT 点没有任何一点被预测正确，不一定是该标签在整个预测里完全没有出现。新增 GT 缺失标签按全部合法部件统计。','',
        '## 具体点云对照','',
        '下列案例在评测后选取：Lamp 中 GT 至少 20 点、正确点至少增减 10 点的部件改善/退化例；全类别中 GT 为 15–102 点且正确点至少增加 8 点的小部件改善例；以及 GT 缺失标签被新增误报的例子。前三者按部件 IoU 变化选极端例，最后一例按新增误报点数选择；为保证图形可辨认，投影宽高比限制在 0.3–3.3。只说明现象，不代表出现频率。所有面板使用相同点、同一视角，来自真实预测。','',
        'GT 缺失且预测也缺失的部件 IoU 按 1 计，只要新增误报便降为 0，因此少量点也可能引起物体 mIoU 的较大变化。GT 缺失表示当前采样/标注中没有该标签，不能据此断定物理结构不存在或标注有错。','']
    for c in cases:lines += [f'### {c["reason"]}：{c["category"]} Part{c["part"]}', '',f'物体：`{c["object_id"]}`。物体平均 IoU 变化 {c["delta"]*100:+.2f} 个百分点。', '',f'![{c["reason"]}]({c["file"]})','']
    lines += ['## 开发集与旧 audit','',table(['数据','方法','Instance mIoU','Class mIoU','小部件 IoU'],[[s,g]+[f'{float(lookup[s,g][k])*100:.2f}%' for k in metric] for s in ['development','audit'] for g in ['XYZ+N','XYZ+N+B_raw','XYZ+N+B']]),'',
        '## 实验范围与核验','',
        '- 法向量骨干保持冻结，B 版仍是 25,490 参数。法向量只进入原骨干；纠错头不增加直接法向量通道，局部几何支路仍使用相对 XYZ。',
        '- 同一份 12,105 训练物体、1,499 开发物体、368 旧 audit、2,874 测试物体，采样种子 42、每物体 2,048 点。和 XYZ 组逐物体核对坐标、GT、类别及合法部件一致。',
        '- 候选点是法向量骨干自身置信度最低的 409 个点，因此具体点集与 XYZ 组可能不同。两种骨干也是原先各自训练、各自选出的检查点。它反映相同纠错策略在各自骨干上的结果，不能把差别全部归因于某一个特征通道。',
        '- B 版随机初始化，种子 42，AdamW、24 轮、原损失权重、固定末轮及置信度筛选沿用 XYZ 组。只更新纠错头，未微调原法向量模型，也未重新估计法向量。',
        '- 先完成训练并锁定末轮权重哈希，再导出本轮测试特征及评测。原骨干选过验证集，整个数据集也已用于此前分析；这是一轮已知数据上的后续实验，不是新盲测。',
        '- 独立混淆矩阵重新计算逐物体、类别和汇总指标，并核对候选点、合法标签、候选范围外不修改及源骨干哈希；法向量验证集原始预测与先前固定提议缓存一致。详见 verification.json。','',
        '- 测试导出前为锁定文件补充等值的 sha256 字段别名，以兼容导出器。训练协议、训练代码和已锁定权重字节均保持不变；原锁定文件与接口记录另存，独立核验也检查了这一点。统一运行入口为 run_experiment.py。','',
        '## 文件','',
        '`four_group_summary.csv`、`four_group_category.csv`、`four_group_category_part.csv` 保存四组对照；`evaluation_summary.csv`、`evaluation_per_object.csv` 保存本轮原始指标；`models/seed_42/final_epoch.pth` 是实际训练权重。特征缓存、逐候选点概率和优化器恢复文件只留本机，不上传 Git/LFS。','']
    (ROOT/'法向量组纠错实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (ROOT/'artifact_checks.json').write_text(json.dumps(dict(all_passed=True,case_count=len(cases),case_TP_FP_checked=True,paired_test_objects=len(meta['objects']),four_group_part_rows=len(part_summary)),indent=2),encoding='utf-8')
    print('normal report, four-group tables and six figures saved')

if __name__=='__main__':main()
