"""Report all screened coefficients, including harm; never choose on test."""
import csv
import gzip
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('REFINER_SOURCE',str(ROOT.parent/'light_refiner_20261118')))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})

def read(path):
    path=Path(path)
    if not path.exists():path=path.with_suffix(path.suffix+'.gz')
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def pct(r,k):return f'{float(r[k])*100:.2f}%'
def name(c,s=42):return f'lambda_{c:g}_seed_{s}'

def main():
    assert json.loads((ROOT/'verification.json').read_text(encoding='utf-8'))['all_passed']
    decision=json.loads((ROOT/'development_decision.json').read_text(encoding='utf-8'));lock=json.loads((ROOT/'locked_models.json').read_text(encoding='utf-8'))
    summary=read(ROOT/'evaluation_summary.csv');index={(r['split'],r['name'],r['policy']):r for r in summary}
    parts=read(ROOT/'evaluation_per_object_part.csv');categories=read(ROOT/'evaluation_category.csv')
    absorption={(r['split'],r['name'],r['policy']):r for r in read(ROOT/'small_part_absorption.csv')}
    stages={(r['split'],r['name'],r['policy']):r for r in read(ROOT/'small_part_stages.csv')}
    coeff=decision['selected_coefficient'] if decision['replicate'] else .1
    order=[('original','keep')]+[(name(c),'confidence') for c in [0.,.1,.3]]
    labels={'original':'XYZ 原模型',name(0):'原 B 二判',name(.1):'B＋0.1 Dice',name(.3):'B＋0.3 Dice'}
    colors=['#94a3b8','#4e879e','#70935d','#aa8156'];metrics=['instance_miou','class_miou','small_mean_iou'];metric_names=['Instance mIoU','Class mIoU','小部件平均 IoU']
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
    for ax,k,title in zip(axes,metrics,metric_names):
        values=[float(index['test',n,policy][k])*100 for n,policy in order]
        ax.scatter(range(4),values,c=colors,s=65,zorder=3);ax.plot(range(4),values,c='#d4dce5',zorder=1)
        for j,y in enumerate(values):ax.annotate(f'{y:.2f}',(j,y),xytext=(0,10),textcoords='offset points',ha='center')
        ax.set_xticks(range(4),['XYZ','B','B＋Dice .1','B＋Dice .3'],rotation=22);ax.set_xlim(-.35,3.35)
        spread=max(values)-min(values);pad=max(.18,spread*.25);ax.set_ylim(min(values)-pad,max(values)+pad);ax.set_title(title);ax.set_ylabel('%');ax.grid(alpha=.2)
    fig.suptitle('种子 42：B 架构、候选点、训练预算、置信度接受规则一致')
    fig.savefig(ROOT/'01_二判均衡监督对照.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for c,color in zip([.1,.3],colors[2:]):
        curve=read(ROOT/f'models/{name(c)}/training_curve.csv')
        for ax,k in zip(axes,['ce','dice']):ax.plot([int(r['epoch']) for r in curve],[float(r[k]) for r in curve],label=f'λ={c:g}',c=color)
    for ax,title in zip(axes,['原加权 CE','完整物体的部件宏平均 Dice 损失']):ax.set_title(title);ax.set_xlabel('训练轮次');ax.grid(alpha=.2);ax.legend()
    fig.savefig(ROOT/'02_训练曲线.png',dpi=180);plt.close(fig)
    bins=read(ROOT/'point_count_bins.csv');bin_names=['1-32','33-64','65-102','103-256','>256']
    fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
    for (n,policy),color in zip(order,colors):
        rows={r['point_bin']:r for r in bins if r['split']=='test' and r['name']==n and r['policy']==policy}
        ax.plot(range(5),[float(rows[b]['mean_iou'])*100 for b in bin_names],'o-',label=labels[n],c=color)
    ax.set_xticks(range(5),bin_names);ax.set_xlabel('物体内该 GT 部件的采样点数');ax.set_ylabel('GT 存在部件平均 IoU（%）');ax.set_title('按部件点数分组');ax.legend();ax.grid(alpha=.2)
    fig.savefig(ROOT/'03_点数分组.png',dpi=180);plt.close(fig)
    # Fixed diagnostic coefficient .1 when dev selects none; show gains AND harms.
    ce_parts={(r['object_id'],int(r['part'])):r for r in parts if r['split']=='test' and r['name']==name(0) and r['policy']=='confidence'}
    dice_parts=[r for r in parts if r['split']=='test' and r['name']==name(coeff) and r['policy']=='confidence']
    meta=json.loads((SOURCE/'feature_cache/test/manifest.json').read_text(encoding='utf-8'))['objects'];pos={e['object_id']:i for i,e in enumerate(meta)}
    points=np.load(SOURCE/'feature_cache/test/points.npy',mmap_mode='r');truth=np.load(SOURCE/'feature_cache/test/truth.npy',mmap_mode='r');legal=np.load(SOURCE/'feature_cache/test/allowed.npy',mmap_mode='r')
    preds={}
    for n,policy in [('original','keep'),(name(0),'confidence'),(name(coeff),'confidence')]:
        with np.load(ROOT/'predictions'/f'test_{n}_{policy}_labels.npz') as a:preds[n]=a['labels']
    def project(i):
        xyz=points[i];az,el=np.deg2rad(25),np.deg2rad(12)
        return xyz[:,0]*np.cos(az)+xyz[:,2]*np.sin(az),xyz[:,1]*np.cos(el)+(-xyz[:,0]*np.sin(az)+xyz[:,2]*np.cos(az))*np.sin(el)
    eligible=[]
    for r in dice_parts:
        u,v=project(pos[r['object_id']]);aspect=np.ptp(u)/max(np.ptp(v),1e-9)
        if .25<=aspect<=4:eligible.append(r)
    cases=[];used=set();(ROOT/'cases').mkdir(exist_ok=True)
    for role in ['gain','harm','absent']:
        pool=[r for r in eligible if r['object_id'] not in used]
        delta=lambda r:float(r['iou'])-float(ce_parts[r['object_id'],int(r['part'])]['iou'])
        if role in ['gain','harm']:
            pool=[r for r in pool if 10<=int(r['gt'])<=102]
            if not pool:continue
            r=(max if role=='gain' else min)(pool,key=delta)
            if (role=='gain' and delta(r)<=0) or (role=='harm' and delta(r)>=0):continue
            reason='小部件改善例' if role=='gain' else '小部件退化例'
        else:
            pool=[r for r in pool if int(r['gt'])==0 and int(r['fp'])>int(ce_parts[r['object_id'],int(r['part'])]['fp'])]
            if not pool:continue
            r=max(pool,key=lambda r:int(r['fp'])-int(ce_parts[r['object_id'],int(r['part'])]['fp']));reason='GT 缺失部件误报增加例'
        used.add(r['object_id']);i=pos[r['object_id']];p=int(r['part']);u,v=project(i);g=truth[i];target=g==p
        palette=dict(zip(legal[i][legal[i]>=0],['#2563eb','#f07d16','#16a563','#a855f7','#d82d51','#7891a9']))
        fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained');stats=[]
        for j,(n,z) in enumerate([('GT',g)]+[(n,preds[n][i]) for n in ['original',name(0),name(coeff)]]):
            axes[0,j].scatter(u,v,c=[palette[k] for k in z],s=5,linewidths=0,alpha=.85);axes[0,j].set_title('GT' if n=='GT' else labels[n])
            ax=axes[1,j];ax.scatter(u,v,c='#d5dfe9',s=4,linewidths=0,alpha=.5)
            if n=='GT':ax.scatter(u[target],v[target],c='#ce5869',s=16,linewidths=0);ax.set_title(f'Part{p} GT：{target.sum()} 点')
            else:
                tp=target&(z==p);fn=target&(z!=p);fp=~target&(z==p)
                for mask,color in [(fn,'#e18a2f'),(fp,'#a445bd'),(tp,'#17977c')]:ax.scatter(u[mask],v[mask],c=color,s=14,linewidths=0)
                ax.set_title(f'正确真点 {tp.sum()}；假阳性 {fp.sum()}');stats.append(dict(name=n,tp=int(tp.sum()),fp=int(fp.sum())))
            for a in [axes[0,j],ax]:a.set_aspect('equal');a.axis('off')
        fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='',c=c,label=l) for c,l in [('#ce5869','GT 目标部件'),('#17977c','正确真点'),('#e18a2f','漏掉真点'),('#a445bd','误收其他点')]],loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle(f'{r["category"]} Part{p}｜{reason}｜λ={coeff:g}')
        file=f'cases/{len(cases)+1:02d}_{r["category"]}_Part{p}.png';fig.savefig(ROOT/file,dpi=155,bbox_inches='tight');plt.close(fig)
        cr=ce_parts[r['object_id'],p];assert stats[-1]['tp']==int(r['tp']) and stats[-1]['fp']==int(r['fp']) and stats[-2]['tp']==int(cr['tp']) and stats[-2]['fp']==int(cr['fp'])
        cases.append(dict(object_id=r['object_id'],category=r['category'],part=p,GT=int(target.sum()),file=file,reason=reason,coefficient=coeff,posthoc_selection=True,stats=stats,
            delta_iou=delta(r),delta_tp=int(r['tp'])-int(cr['tp']),delta_fp=int(r['fp'])-int(cr['fp'])))
    (ROOT/'selected_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    b=index['test',name(0),'confidence']
    lines=['# 二判小模型的部件均衡监督实验','',
        '## 研究问题与结论','',
        '本实验检验：在既有 B 二判的错点、小部件加权 CE 之外，加入按部件平均的 Dice，能否进一步改善小部件。它与上一轮“仅微调法向量骨干最后分类层”分开，训练对象是 25,490 参数的 XYZ+B 纠错头。','',
        ('开发集达到预设条件，选择 λ='+str(coeff)+'，补充种子 7、123 的配对比较。' if decision['replicate'] else '开发集没有系数达到预设的追加复现条件，因此止于种子 42。完整报告两个系数，不根据测试集选最优系数或调整接受阈值。'),'',
        table(['方法']+metric_names,[[labels[n]]+[pct(index['test',n,pol],k) for k in metrics] for n,pol in order]),'',
        table(['相对原 B（二判）','整体变化/百分点','小部件变化/百分点','小部件误报点变化'],[[labels[name(c)],f'{(float(index["test",name(c),"confidence"]["instance_miou"])-float(b["instance_miou"]))*100:+.3f}',f'{(float(index["test",name(c),"confidence"]["small_mean_iou"])-float(b["small_mean_iou"]))*100:+.3f}',int(index['test',name(c),'confidence']['small_fp'])-int(b['small_fp'])] for c in [.1,.3]]),'',
        '本轮总体判断：Dice 有很小的附加变化，未达到开发集追加复现条件，暂不替换原 B。测试集 λ=0.1 的整体 IoU 略升，λ=0.3 的小部件 IoU 略升而整体略降，两组小部件误报均增加。结合开发集的小幅变化，当前证据不足以支持继续扩大这一方向的实验。','',
        '这些是种子 42 的固定末轮结果；只有经过配对种子复现的变化才有跨种子证据。应区分相对 XYZ 原模型的二判收益，和相对原 B 的 Dice 附加收益。不能根据这一轮断言方法普遍无效，也不能把微小差异写成稳定提升。','',
        '![测试集对照](01_二判均衡监督对照.png)','',
        '## 开发集选择与复现预算','',
        table(['系数']+metric_names+['小部件精确率'],[[r['coefficient']]+[f'{r[k]*100:.3f}%' for k in metrics+['small_precision']] for r in decision['development']]),'',
        '训练前约定：相对原 B，开发集小部件 IoU 至少提高 1.0 个百分点，Instance 下降不超过 0.2、Class 下降不超过 0.5、小部件精确率下降不超过 2.0 个百分点。符合条件时按小部件 IoU、Instance IoU、较小系数依次选择；只为所选系数补充种子 7、123。','']
    if decision['replicate']:
        paired=[]
        for s in [42,7,123]:
            r0=index['test',name(0,s),'confidence'];r1=index['test',name(coeff,s),'confidence']
            paired.append([s,pct(r0,'instance_miou'),pct(r1,'instance_miou'),pct(r0,'small_mean_iou'),pct(r1,'small_mean_iou'),f'{(float(r1["small_mean_iou"])-float(r0["small_mean_iou"]))*100:+.3f}'])
        lines+=['## 三个配对种子','',table(['种子','B 整体','Dice 整体','B 小部件','Dice 小部件','小部件变化/百分点'],paired),'']
        agg=[]
        for c in [0.,coeff]:
            for k in metrics:
                values=np.array([float(index['test',name(c,s),'confidence'][k])*100 for s in [42,7,123]])
                agg.append(dict(coefficient=c,metric=k,mean_percent=float(values.mean()),sample_std_pp=float(values.std(ddof=1))))
        with (ROOT/'paired_seed_aggregate.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(agg[0]));w.writeheader();w.writerows(agg)
        lines += [table(['系数','指标','均值 ± 样本标准差'],[[r['coefficient'],r['metric'],f'{r["mean_percent"]:.3f} ± {r["sample_std_pp"]:.3f}%'] for r in agg]),'']
    lines+=['## 训练与完整物体 Dice','',
        '- 骨干冻结，复用 XYZ 原有缓存与同一份固定采样；train 12,105、development 1,499、audit 368、test 2,874，物体 ID 互不交叉。',
        '- 每个物体仍选合法标签最大概率最低的 409/2,048 个点；B 的 32 邻居分支、初始化、小批顺序、AdamW、24 轮预算保持一致。学习率 0.001，余弦降至 0.0001，batch 32，梯度裁剪 5。',
        '- 原 CE 权重为 1＋2×首判错误＋1×GT 小部件；归一化仍是加权损失总和除以权重总和。不是首次加入小部件点权重。',
        '- 将候选点的 B 合法标签概率填回完整物体概率；未选点沿用冻结首判概率。对 GT 存在部件计算 D=(2Σpg+1e−6)/(Σp+Σg+1e−6)，先平均部件的 1−D，再平均物体。损失为原加权 CE＋λDice。',
        '- Dice 不含硬置信度筛选，不只看候选点子集；候选点以外不产生梯度。GT 缺失部件不参与 Dice 平均，仍受 CE 约束。GT 仅参与训练损失和离线指标。',
        '- 推理维持旧规则：新最大概率不低于原最大概率才接受改动；同时完整报告无筛选的原始覆盖。原 B 的正向配置历史上是次要分析，本轮明确将其作为固定比较方案。',
        '- λ=0 的损失及全部参数梯度逐元素等于旧损失，且缓存、顺序、优化器与预算一致，因此复用历史最终权重；没有复用旧实验按原始覆盖规则选出的 epoch 0 身份模型。','',
        '![训练曲线](02_训练曲线.png)','',
        '## 原始覆盖与置信度接受','',
        table(['方法','策略']+metric_names+['改对点','改错点'],[[labels[n],pol]+[pct(index['test',n,pol],k) for k in metrics]+[index['test',n,pol]['wrong_to_right'],index['test',n,pol]['right_to_wrong']] for n in [name(0),name(.1),name(.3)] for pol in ['raw','confidence']]),'',
        '## 小部件收益与代价','',
        '小部件定义为每个物体 GT 存在且采样点数 1–102（≤5%）。部件 IoU 按部件实例宏平均；召回和精确率按小部件点汇总，权重口径不同。','',
        table(['方法','小部件 IoU','召回率','精确率','小部件误报点','新增 GT 缺失标签'],[[labels[n]]+[pct(index['test',n,pol],k) for k in ['small_mean_iou','small_recall','small_precision']]+[index['test',n,pol]['small_fp'],index['test',n,pol]['new_absent_part_activations']] for n,pol in order]),'',
        table(['方法','小部件改对/改错','原本全漏中有恢复','恢复至少一半'],[[labels[n],f'{index["test",n,pol]["small_wrong_to_right"]} / {index["test",n,pol]["small_right_to_wrong"]}',index['test',n,pol]['wholly_missed_small_any_recovered'],index['test',n,pol]['wholly_missed_small_half_recovered']] for n,pol in order]),'',
        table(['方法','小部件 GT 点全错实例','零预测标签实例','小部件错点','错到更大部件','错到最大部件'],[[labels[n]]+[absorption['test',n,pol][k] for k in ['small_no_correct_GT_point','small_no_predicted_label','small_wrong_points','wrong_to_larger','wrong_to_largest']] for n,pol in order]),'',
        table(['方法','GT 缺失但被预测的部件实例','这些标签的预测点数'],[[labels[n],absorption['test',n,pol]['absent_predicted_instances'],absorption['test',n,pol]['absent_predicted_points']] for n,pol in order]),'',
        '“GT 点全错”与“完全没有预测该标签”不同；标签可能被预测在错误位置。新增 GT 缺失标签是相对 XYZ 首判的新增实例，绝对 GT 缺失误报表则包含首判已有误报。更大/最大部件按同一物体 GT 点数判断。','',
        '## 小部件错点在二判各环节的去向','',
        table(['方法','首判小部件错点','未选中','选中但新答案仍错','答案正确但未接受','最终救回'],[[labels[n]]+[stages['test',n,'confidence'][k] for k in ['small_initial_wrong','not_selected','proposal_wrong','correct_proposal_rejected','recovered']] for n in [name(0),name(.1),name(.3)]]),'',
        '各行后三项加未选中等于首判小部件错点。这张表将“新答案有没有更好”与“置信度是否愿意接受”分开；只看最终 IoU 无法区分这两种变化。未选中数量由首判固定，Dice 无法改变。','',
        '种子 42 的测试集中，7,615 个已选中的首判小部件错点，原 B 给出 3,062 个正确提议；Dice 0.1、0.3 分别为 3,101、3,082，只多 39、20 个。正确提议被拒绝的数量则从 1,231 降至 1,174、1,133；汇总后最终救回从 1,831 增至 1,927、1,949。这里是汇总计数分解，并非对同一批点的逐点因果归因。第二份答案仍错的数量依然约 4,500，说明本轮损失调整没有明显消除这个主要瓶颈。','',
        '原 CE 已对错点和小部件加权，Dice 的附加作用可能有限；此外，候选覆盖与接受规则也限制最终收益。这些是对结果的解释候选，本轮没有通过额外消融单独证明其中哪一项是原因。建议将本轮作为监督形式的补充对照，保留已完成多种子复现的原 B 作为主方案，转向课程论文与展示整理。','',
        '![部件点数组](03_点数分组.png)','',
        '## 点云案例与逐类别结果','',
        f'本节采用 λ={coeff:g}：'+('开发集选定配置。' if decision['replicate'] else '固定以 λ=0.1 展示未选中配置的诊断，并非测试集选优。')+' 同时展示改善和代价。案例在查看结果后按小部件 IoU 变化极值及 GT 缺失误报增量选取；改善/退化例的 GT 点数限制为 10–102，误报例 GT 为零；投影宽高比 0.25–4。不代表发生频率。','']
    for c in cases:lines+=[f'### {c["category"]} Part{c["part"]}：{c["reason"]}','',f'GT {c["GT"]} 点；相对原 B 的正确真点变化 {c["delta_tp"]:+d}、假阳性变化 {c["delta_fp"]:+d}、IoU 变化 {c["delta_iou"]*100:+.2f} 个百分点。所有图使用相同视角。','',f'![{c["reason"]}]({c["file"]})','']
    catindex={(r['name'],r['category']):r for r in categories if r['split']=='test' and r['policy']=='confidence'}
    lines+=[table(['类别','原 B','B＋Dice','变化/百分点'],[[cat,pct(catindex[name(0),cat],'instance_miou'),pct(catindex[name(coeff),cat],'instance_miou'),f'{(float(catindex[name(coeff),cat]["instance_miou"])-float(catindex[name(0),cat]["instance_miou"]))*100:+.3f}'] for cat in sorted({r['category'] for r in categories})]),'',
        '## 证据边界与复核','',
        '训练前写入协议及代码、缓存、骨干哈希；开发集确定是否复现，全部新权重锁定后再生成 audit/test 预测。测试集和种子 42 基线曾用于前序研究，不能称为全新盲测。本轮只涉及固定特征上的小头训练，不代表端到端重新训练骨干的效果。','',
        '候选点外的错点仍不能纠正。Dice 优化的是全物体软概率，与最终 argmax 和置信度接受并不完全一致；小部件召回提升可能伴随更多误报，必须同时报告。没有扩展法向量实验，也没有按测试结果调整超参数。','',
        '独立脚本从保存的逐点标签构造混淆矩阵，复核每物体、每部件、16 类和汇总；重新构造候选点与置信度接受规则，复核不改候选点外标签、合法标签、基线复现、模型/代码哈希与追加复现条件。详见 `verification.json`。','',
        '## 文件与运行','',
        '`study.py` 是完整物体 Dice；`run_experiment.py` 负责训练、开发集决定与固定权重评测；`preflight.py` 做损失/梯度等价及数值检查。`verify_results.py` 独立复核，`make_report.py` 生成图表与本报告。','',
        '本机运行：使用含 PyTorch/CUDA 的环境执行 `run_experiment.py`，再用含 NumPy/Matplotlib 的环境执行 `verify_results.py`、`make_report.py`。需要相邻原 XYZ 二判和多种子目录的缓存、基线权重；可用 `REFINER_SOURCE` 指定首轮目录，原公共模块内仓库路径也需按实际位置配置。GitHub 不包含原始缓存和逐点预测，不能仅克隆后直接重跑。大于 8 MB 的部件明细以无损 `.csv.gz` 保存。','']
    (ROOT/'二判部件均衡监督实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (ROOT/'README.md').write_text('# B 二判的部件均衡监督\n\n[完整报告](二判部件均衡监督实验报告.md)。只改变 B 训练损失，复用冻结 XYZ 缓存与历史匹配基线；完整保留 λ=0.1、0.3 的结果和开发集复现决定。\n',encoding='utf-8')
    print(json.dumps(dict(report=True,cases=len(cases),replicated=decision['replicate']),ensure_ascii=False))

if __name__=='__main__':main()
