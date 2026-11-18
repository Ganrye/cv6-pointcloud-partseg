"""Post-fit diagnosis only. Does not change models, masks or chosen thresholds."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

HERE=Path(__file__).resolve().parent
FONT=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
def read(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csvwrite(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def number(r,k):return float(r[k])
def percent(r,k):return f'{100*number(r,k):.2f}%'
def get_final(o,kind,threshold):
    tr=HERE/'audit_traces'/kind/'objects'/o['trace_file']
    with np.load(tr) as a:return a['final'].copy(),a['accepted'].copy()

def main():
    summary=[r for r in read('strategy_summary.csv') if r['partition']=='audit'];by={r['strategy']:r for r in summary}
    obj=[r for r in read('per_object.csv') if r['partition']=='audit'];objby={(r['strategy'],r['object_id']):r for r in obj}
    parts=[r for r in read('per_object_part.csv') if r['partition']=='audit']
    partby={(r['strategy'],r['object_id'],r['part']):r for r in parts}
    object_part_count={identity:sum(r['strategy']=='keep_first' and r['object_id']==identity for r in parts) for strategy,identity in objby if strategy=='keep_first'}
    category_counts={c:sum(r['strategy']=='keep_first' and r['category']==c for r in obj) for c in {r['category'] for r in obj}}
    absence=[];new_absence=[]
    for r in summary:
        strategy=r['strategy'];prs=[p for p in parts if p['strategy']==strategy]
        absent=[p for p in prs if int(p['gt'])==0]
        added=[];removed=[];present_delta=0.;absent_delta=0.;present_class=0.;absent_class=0.
        for p in prs:
            base=partby['keep_first',p['object_id'],p['part']]
            delta=(float(p['iou'])-float(base['iou']))/object_part_count[p['object_id']]
            if int(p['gt']):
                present_delta+=delta;present_class+=delta/category_counts[p['category']]/len(category_counts)
            else:
                absent_delta+=delta
                absent_class+=delta/category_counts[p['category']]/len(category_counts)
                if int(base['predicted'])==0 and int(p['predicted'])>0:
                    added.append(p)
                    new_absence.append(dict(strategy=strategy,object_id=p['object_id'],category=p['category'],part=p['part'],
                        gt=0,new_false_positive_points=p['predicted'],object_instance_delta_pp=100*(float(objby[strategy,p['object_id']]['instance_iou'])-float(objby['keep_first',p['object_id']]['instance_iou']))))
                if int(base['predicted'])>0 and int(p['predicted'])==0:removed.append(p)
        row=dict(strategy=strategy,absent_gt_part_instances=len(absent),absent_parts_falsely_predicted=sum(int(p['predicted'])>0 for p in absent),
            newly_activated_absent_parts=len(added),removed_absent_false_labels=len(removed),
            present_part_contribution_to_instance_delta_pp=100*present_delta/int(r['objects']),
            absent_part_contribution_to_instance_delta_pp=100*absent_delta/int(r['objects']),
            present_part_contribution_to_class_delta_pp=100*present_class,
            absent_part_contribution_to_class_delta_pp=100*absent_class)
        assert abs(row['present_part_contribution_to_instance_delta_pp']+row['absent_part_contribution_to_instance_delta_pp']-100*(float(r['instance_miou'])-float(by['keep_first']['instance_miou'])))<1e-10
        assert abs(100*(present_class+absent_class)-100*(float(r['class_miou'])-float(by['keep_first']['class_miou'])))<1e-10
        absence.append(row)
    csvwrite('absence_effects.csv',absence);csvwrite('new_absent_label_cases.csv',new_absence)

    labels={'keep_first':'保留初判','accept_all_fixed_proposals':'全部接受固定建议','confidence_gain':'置信度增益规则',
        'error_gate_tuned':'初判错误目标','gain_gate_tuned':'修改收益目标','gt_oracle_offline_only':'GT理想选择（仅离线）'}
    strategies=list(labels)
    fig,axs=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    x=np.arange(len(strategies))
    for ax,key,title in [(axs[0],'instance_miou','最终检查子集：Instance mIoU'),(axs[1],'small_mean_iou','GT存在小部件：平均IoU')]:
        bars=ax.bar(x,[100*float(by[s][key]) for s in strategies],color=['#94A3B8','#7188AD','#5674A5','#245EAA','#B84A55','#8DAA8E'])
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=10);ax.set_xticks(x,[labels[s].replace('固定','\n固定').replace('目标','\n目标').replace('（','\n（') for s in strategies],fontproperties=FONT,fontsize=9)
        ax.set_title(title,fontproperties=FONT);ax.set_ylabel('%');ax.set_ylim(0,100 if key=='instance_miou' else 50)
    fig.savefig(HERE/'结果_总体与小部件.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for ax,key,title in [(axs[0],'wrong_to_right','修改建议被接受后：错改对'),(axs[1],'right_to_wrong','修改建议被接受后：对改错')]:
        sts=['accept_all_fixed_proposals','confidence_gain','error_gate_tuned','gain_gate_tuned']
        bars=ax.bar(range(4),[int(by[s][key]) for s in sts],color=['#94A3B8','#5674A5','#245EAA','#B84A55']);ax.bar_label(bars,padding=3)
        ax.set_xticks(range(4),[labels[s] for s in sts],fontproperties=FONT,fontsize=10);ax.set_title(title,fontproperties=FONT);ax.set_ylim(0,13000)
    fig.savefig(HERE/'结果_修正与误改.png',dpi=170);plt.close(fig)

    # Trace-linked cases are selected after evaluation, solely for explanation.
    meta=json.loads((HERE/'cache/manifest.json').read_text());entries={e['object_id']:e for e in meta['objects']}
    audit_entries=[e for e in meta['objects'] if e['partition']=='audit']
    trace_index={e['object_id']:f'{i:04d}.npz' for i,e in enumerate(audit_entries)}
    selected=[]
    for cat in ('Earphone','Rocket'):
        r=next(r for r in obj if r['strategy']=='gain_gate_tuned' and r['category']==cat)
        selected.append((r['object_id'],'缺失部件被误激活',None))
    gains=[r for r in obj if r['strategy']=='gain_gate_tuned']
    best=max(gains,key=lambda r:float(r['instance_iou'])-float(objby['keep_first',r['object_id']]['instance_iou']))
    selected.append((best['object_id'],'物体IoU改善案例',None))
    persistent=[p for p in parts if p['strategy']=='gain_gate_tuned' and p['small']=='True' and int(p['gt'])>=15 and int(p['predicted'])==0 and int(partby['keep_first',p['object_id'],p['part']]['predicted'])==0]
    persistent.sort(key=lambda p:(p['category']!='Motorbike',-int(p['gt'])))
    if persistent:selected.append((persistent[0]['object_id'],'小部件整块遗漏仍未恢复',int(persistent[0]['part'])))
    fully_covered=[]
    for pr in persistent:
        entry=entries[pr['object_id']]
        with np.load(HERE/'cache'/entry['file']) as a:
            target_mask=a['truth']==int(pr['part']);idx=a['candidate_idx']
            if int(target_mask[idx].sum())==int(pr['gt']) and int(np.sum(target_mask[idx]&(a['proposal'][idx]==int(pr['part']))))==0:
                fully_covered.append(pr)
    if fully_covered:
        pr=max(fully_covered,key=lambda p:int(p['gt']))
        selected.append((pr['object_id'],'候选完全覆盖但固定建议未给出正确答案',int(pr['part'])))
    boundary=json.loads((HERE/'audit_boundary_proxy.json').read_text())
    if boundary['case']:selected.append((boundary['case']['object_id'],'GT邻域混合区域的局部修正案例',None))
    case_dir=HERE/'cases';case_dir.mkdir(exist_ok=True);cases=[]
    for index,(identity,reason,target) in enumerate(selected,1):
        e=entries[identity]
        with np.load(HERE/'cache'/e['file']) as a:d={k:a[k] for k in a.files}
        with np.load(HERE/'audit_traces/error/objects'/trace_index[identity]) as a:old=a['final'].copy()
        with np.load(HERE/'audit_traces/gain/objects'/trace_index[identity]) as a:new=a['final'].copy();accepted=a['accepted'].copy()
        p=d['points'];g=d['truth'];f=d['first'];q=f.copy();q[d['candidate_idx']]=d['proposal'][d['candidate_idx']]
        az=np.deg2rad(25);el=np.deg2rad(12)
        u=p[:,0]*np.cos(az)+p[:,2]*np.sin(az);v=p[:,1]*np.cos(el)+(-p[:,0]*np.sin(az)+p[:,2]*np.cos(az))*np.sin(el)
        colors=['#2563EB','#F07D16','#16A563','#A855F7','#D82D51','#7891A9'];palette={part:colors[j%len(colors)] for j,part in enumerate(d['allowed'])}
        fig,axs=plt.subplots(1,6,figsize=(17,3.4),constrained_layout=True)
        views=[g,f,q,old,new,((f==g)&(new!=g)).astype(int)]
        titles=['GT','XYZ initial','Fixed proposal','Error-target gate','Gain-target gate','New errors (red)']
        for j,(ax,pred,title) in enumerate(zip(axs,views,titles)):
            if j==5:
                col=np.where(pred.astype(bool),'#E32748','#CBD5E1');size=np.where(pred.astype(bool),13,5)
            else:col=[palette[z] for z in pred];size=np.full(len(g),7)
            ax.scatter(u,v,c=col,s=size,linewidths=0,alpha=.85);ax.set_aspect('equal');ax.axis('off');ax.set_title(title,fontsize=11);ax.margins(.08)
        fig.suptitle(e['category']+' / '+identity.split('/')[-1],fontsize=12)
        file=f'cases/{index:02d}_{e["category"]}.png';fig.savefig(HERE/file,dpi=170);plt.close(fig)
        info=dict(object_id=identity,category=e['category'],selection_reason=reason,posthoc_selection=True,target_part=target,file=file,
            first_instance_iou=float(objby['keep_first',identity]['instance_iou']),gain_instance_iou=float(objby['gain_gate_tuned',identity]['instance_iou']),
            changed=int(np.sum(new!=f)),wrong_to_right=int(np.sum((f!=g)&(new==g))),right_to_wrong=int(np.sum((f==g)&(new!=g))))
        info['cleared_absent_parts']=[dict(part=int(part),old_false_positive=int(np.sum(f==part))) for part in d['allowed'] if not (g==part).any() and (f==part).any() and not (new==part).any()]
        if target is not None:
            mask=g==target;candidate=np.zeros(2048,bool);candidate[d['candidate_idx']]=True
            info.update(gt_target_points=int(mask.sum()),target_points_in_candidates=int((mask&candidate).sum()),
                first_target_correct=int(((f==target)&mask).sum()),fixed_proposal_target_correct=int(((q==target)&mask).sum()),gain_target_correct=int(((new==target)&mask).sum()))
        cases.append(info)
    (HERE/'selected_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')

    fit=json.loads((HERE/'fit_log.json').read_text());ci=json.loads((HERE/'audit_bootstrap.json').read_text());choices=json.loads((HERE/'chosen_thresholds.json').read_text())
    base=by['keep_first'];err=by['error_gate_tuned'];gain=by['gain_gate_tuned']
    bs=number(base,'beneficial_proposals');hs=number(base,'harmful_proposals');ns=number(base,'neutral_wrong_proposals')
    table='\n'.join(f"| {labels[s]} | {percent(by[s],'instance_miou')} | {percent(by[s],'class_miou')} | {percent(by[s],'small_mean_iou')} | {int(by[s]['wrong_to_right']):,} | {int(by[s]['right_to_wrong']):,} |" for s in strategies)
    absence_by={r['strategy']:r for r in absence}
    case_paragraphs=[]
    for i,c in enumerate(cases,1):
        text=f"### 案例{i}：{c['category']}，{c['selection_reason']}\n\n物体`{c['object_id']}`。Instance IoU从{c['first_instance_iou']*100:.2f}%到{c['gain_instance_iou']*100:.2f}%，错改对{c['wrong_to_right']}点、对改错{c['right_to_wrong']}点。\n\n![{c['selection_reason']}]({c['file']})"
        if c['target_part'] is not None:
            text+=f"\n\nPart{c['target_part']}有{c['gt_target_points']}个真实点，其中{c['target_points_in_candidates']}个进入候选区，固定提议正确找回{c['fixed_proposal_target_correct']}点、收益门控找回{c['gain_target_correct']}点。"
        if c['cleared_absent_parts']:
            text+='\n\n大幅IoU改善也要核对缺失部件项：'+str(c['cleared_absent_parts'])+'。清除了GT不存在部件的误预测，相应部件项由0恢复为1，不能将全部mIoU增幅解释为大面积几何修复。'
        case_paragraphs.append(text)
    case_text='\n\n'.join(case_paragraphs)
    report=f'''# 固定建议下的接受目标对照：首轮实验

日期：2026-11-16。

## 结论先行

本轮**没有支持“仅把接受器目标从初判错误改成修改收益就能提高效果”**。两个小接受器使用相同特征和参数量，按各自阈值选择集确定阈值后，收益目标的最终检查Instance mIoU为{percent(gain,'instance_miou')}，错误目标为{percent(err,'instance_miou')}。收益目标低{100*(number(err,'instance_miou')-number(gain,'instance_miou')):.3f}个百分点。

相对保留XYZ，收益目标的Instance mIoU增加{100*(number(gain,'instance_miou')-number(base,'instance_miou')):.3f}个百分点，小部件平均IoU增加{100*(number(gain,'small_mean_iou')-number(base,'small_mean_iou')):.3f}个百分点；但Class mIoU由{percent(base,'class_miou')}降至{percent(gain,'class_miou')}。不能据此宣布整体方法成功。

尤其要注意：两个小类在最终检查子集中各只有一个物体，新增了原本GT不存在的部件标签，导致mIoU显著下降。这暴露了**单点纠错收益与完整部件评测之间的差异**。

## 1. 本轮实际做了什么

- 使用已有PointNet XYZ权重初判、独立训练的XYZ+法向量权重提供固定建议，两个骨干全部冻结，没有重训或覆盖旧模型。
- 这是新接受策略实验，**不是丢失的旧PointNet++局部二判的复现**。法向量模型只是固定提议来源，不宣称它是新的局部二判器。
- 对同一1,867个有效验证物体，以同样的2048点、采样种子42配对推理。类别来自数据集物体标签，合法部件约束不从GT部件推断。
- 每物体固定选择XYZ合法部件最大概率最低的409点（约20%），仅初判与提议不同的位置允许改标签。不重新优化选点。
- 按物体、类别内ID哈希划分：拟合1,131个、阈值选择368个、最终检查368个，物体互不重叠。最终检查未参与接受器拟合或阈值选择。
- 原验证集曾用于两个骨干的checkpoint选择，所以最终检查只是**接受器层面的留出子集**，不是完全独立于整个模型开发过程的新测试集。本轮没有读取或调参使用测试集。

输入特征共{fit['feature_dim']}维：初判/候选置信度、间隔、熵、互相标签支持、分布差异、16邻域标签支持、归一化XYZ位置和物体类别/标签。没有GT特征。每个目标使用两个独立线性logit、共{fit['parameters_per_objective']}个参数，无隐藏层、相同正则化及拟合样本，未增加收益目标的容量。

## 2. 两个目标如何比较

错误目标学习`[初判错, 初判对]`；收益目标学习`[错改对, 对改错]`。两者都用两输出BCE、不加类别权重，以两个预测概率之差作为接受分数。

“初判错、候选仍错”的点在错误目标中为第一头正例，在收益目标中为中性（两头均0）。其他情况下二者目标相同。因此这个对照特别检验这类中性点是否足以改变接受行为。

在拟合数据的63,602个可改位置中，中性点只有{fit['positive_target_counts'][0]-fit['positive_target_counts'][2]:,}个，占{100*(fit['positive_target_counts'][0]-fit['positive_target_counts'][2])/fit['fit_eligible_points']:.2f}%；最终检查中为{int(ns):,}/{int(number(base,'eligible_points')):,}，占{100*ns/number(base,'eligible_points'):.2f}%。**本设置中两个监督目标本来就很接近**，不能期待换目标自动带来大量新信息。

阈值只在368个选择物体上，从预先固定的网格挑选Instance mIoU最高者，小部件IoU和修改数只作并列决胜。错误目标阈值{choices['error']['threshold']}，收益目标阈值{choices['gain']['threshold']}；另保留统一0阈值结果，见CSV，没有看到最终检查后再改阈值。

## 3. 最终检查结果

368个物体、753,664个点；GT占比≤5%的小部件82个实例，来自62个物体。小部件IoU仅在GT存在的相应实例上平均。

| 方法 | Instance mIoU | Class mIoU | 小部件平均IoU | 错改对 | 对改错 |
|---|---:|---:|---:|---:|---:|
{table}

GT理想选择只接受GT确认的有益提议，不能部署，也不是网络能力的普遍上界。此处仅表示在固定候选和固定提议下的点级理想接受参考。

![总体与小部件结果](结果_总体与小部件.png)

![修正与误改](结果_修正与误改.png)

收益目标比错误目标多接受612个正确修正，同时多引入874个对改错，净修正反而少262点。统一0阈值时，收益目标Instance mIoU为{percent(by['gain_gate_default'],'instance_miou')}，错误目标为{percent(by['error_gate_default'],'instance_miou')}，同样未超过。

单纯“候选置信度高于初判才改”的规则达到{percent(by['confidence_gain'],'instance_miou')}，Class mIoU为{percent(by['confidence_gain'],'class_miou')}，在本轮是必须保留的简单对照。它与收益目标的Instance结果接近，但不能仅看这一个数决定哪种规则更好。

对象配对bootstrap（2,000次）中，收益目标减错误目标的Instance差值为{ci['gain_tuned_minus_error_tuned']['mean_delta_pp']:.3f}个百分点，95%区间[{ci['gain_tuned_minus_error_tuned']['ci95_low_pp']:.3f}, {ci['gain_tuned_minus_error_tuned']['ci95_high_pp']:.3f}]。该区间只反映本对权重和该对象子集的重采样变化，没有包含训练种子、划分和模型选择不确定性，不能推广为所有二判目标的优劣结论。

## 4. 建议有多少可利用空间

初判共错42,954点，其中29,759个进入候选区（69.28%）。初判与候选不同的位置只有20,342个，包含11,287个有益提议、8,005个有害提议和1,050个仍错的中性提议。

即使用GT完美选择，也只能利用11,287个正确建议，覆盖原错误的26.28%。另有很多候选错点，法向量模型给出的标签和初判相同，接受器无法凭空产生新答案。**候选覆盖、候选答案质量、接受选择是三个独立限制。**

收益门控最终接受10,637个有益提议，但也接受6,921个有害提议；错误门控接受10,025个有益提议、6,047个有害提议。离GT理想选择仍有差距，但换成此次收益目标没有缩小差距。

## 5. 为什么整体mIoU提高，小类却退化

本轮最终检查子集只有1个Earphone、1个Rocket、1个Bag、1个Cap。类别平均受单个物体影响很大，不能将这些类别效果视为稳定结论。

Earphone物体GT不含18，初判也没预测18；收益门控引入20个18点。按既有评测约定，GT与预测都缺失的部件IoU记1，一旦误预测出现就记0。因此该部件项由1降0，足以使三部件物体mIoU下降约三分之一，尽管只涉及少量点。

Rocket物体GT不含42，初判也没有42，收益门控却引入59个42点，同样使缺失部件项由1变0；43还出现额外误收。两个物体的Instance mIoU分别下降约33.73和36.62个百分点。

收益目标相对初判新增{absence_by['gain_gate_tuned']['newly_activated_absent_parts']}个GT缺失标签的误激活，同时消除{absence_by['gain_gate_tuned']['removed_absent_false_labels']}个已有缺失标签误预测。按物体部件数分解，GT存在部件贡献Instance变化{absence_by['gain_gate_tuned']['present_part_contribution_to_instance_delta_pp']:+.3f}个百分点，GT缺失部件贡献{absence_by['gain_gate_tuned']['absent_part_contribution_to_instance_delta_pp']:+.3f}个百分点，两者合计才是最终结果。完整分解见`absence_effects.csv`。

Class mIoU对类别等权：同样的分解中，GT缺失部件项贡献{absence_by['gain_gate_tuned']['absent_part_contribution_to_class_delta_pp']:+.3f}个百分点，GT存在部件项贡献{absence_by['gain_gate_tuned']['present_part_contribution_to_class_delta_pp']:+.3f}个百分点。少数类别只有一个物体，它们的缺失标签误激活比桌子类别中几个修正占更大的类别平均权重，这解释了Instance和Class指标方向不同。

这并不是要求删除缺失部件评测项，而是说明只优化逐点净收益，没有直接控制整部件是否存在、是否误激活。盲目提高小标签倾向会引入新的问题，也不能用“预测点少就删除”来修复，否则又会抹掉真实小部件。

## 6. 实际案例（均为事后选取，不估计发生率）

同一行使用完全相同的点和视角。固定建议只替换候选区域，最后一幅红色标记初判正确但收益门控后错误的位置。案例完整ID与数值见`selected_cases.json`，逐点数组见`audit_traces/`。

{case_text}

### 局部混淆与整块遗漏的区别

对唯一XYZ位置计算16近邻，只要邻域包含不同GT部件就标为“GT邻域混合”。再映射回原采样点计数，初判错点中{100*boundary['first_wrong_mixed_fraction']:.2f}%位于这种区域，修正点中{100*boundary['fixed_mixed_fraction']:.2f}%，新增错误中{100*boundary['harmed_mixed_fraction']:.2f}%。修正和误改都常出现在局部混淆区域，**本轮不能证明二判只修边界、或边界区域天然更值得修改**。

最后的Airplane局部案例修正99点，其中88点在GT邻域混合区域，同时改坏31点；它没有初判整块部件遗漏。与小部件未入候选、候选覆盖却无正确提议的案例并列，可帮助区分失败阶段。该近邻标记只是事后几何代理：稀疏采样可能跨越不同表面，不等于真实边界，GT没有进入接受器。

## 7. 下一步判断

本轮不支持直接继续扩大线性接受器，也不支持宣称“初判错误目标就是此前二判失败的主因”。两目标在当前候选上高度相似，简单改监督目标没有新增几何或语义信息。

更值得下一轮单独检验的是：**对固定提议加入部件存在性或区域完整性约束，能否减少缺失标签误激活，同时保留真实小部件召回。** 对整块遗漏，还应先确认候选来源能否提出正确小部件答案；若候选本身没有正确建议，优先改几何/上下文信息，而不是继续调接受阈值。

目前只记录这个候选方向，不在已查看的最终检查子集上继续调规则。如果要验证，应重新预定数据和评价协议；不能把本轮检查对象再当作未见数据。也需要更多小类别物体或匹配划分核查，单个物体不足以评价类别泛化。

## 复核与产物

- `protocol.json`：导出前固定的规则、目标、容量和阈值选择方法。
- `cache/manifest.json`：1,867个物体、采样与两个checkpoint哈希，全部配对预测可追溯。
- `object_partitions.csv`：拟合/选择/检查对象ID；三部分无交叉。
- `fitted_gates.npz`、`fit_log.json`：接受器参数与收敛记录；本轮拟合成功收敛，不训练骨干。
- `strategy_summary.csv`、`audit_category_summary.csv`、`per_object_part.csv`：完整汇总及逐部件结果。
- `audit_traces/`：两种目标在最终检查对象上的初判、固定建议、接受掩码和最终标签。
- `trace_audit/`：用上一轮独立逐点分析器重新统计，接受数、错改对、对改错均与主脚本一致。
- `pre_fit_checks.json`：梯度、阈值向量化与逐项复算、数据分区及标签合法性核验。

本轮结果是这对冻结模型下的一次接受策略可行性对照；没有新测试集成绩，没有复现旧权重，也没有证明局部二判网络有效。
'''
    (HERE/'固定提议接受实验报告.md').write_text(report,encoding='utf-8')
    core=['protocol.json','export_validation.py','run_acceptance.py','verify_study.py','chosen_thresholds.json','fit_log.json','fitted_gates.npz','strategy_summary.csv','per_object.csv','per_object_part.csv','absence_effects.csv','selected_cases.json','audit_bootstrap.json','audit_boundary_proxy.json','boundary_proxy.py','post_run_checks.json']
    provenance={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in core}
    (HERE/'artifact_hashes.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(report=str(HERE/'固定提议接受实验报告.md'),cases=cases,absence=absence_by['gain_gate_tuned']),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
