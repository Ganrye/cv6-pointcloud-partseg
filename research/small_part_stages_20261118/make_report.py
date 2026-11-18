"""Readable report, plots and real point-cloud examples for the fixed stage audit."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'fixed_proposal_20261116'
fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
STAGES = ['not_selected','proposal_wrong','correct_proposal_rejected','recovered']
LABELS = ['没进入候选区','进入后建议仍错','正确建议被拒绝','成功改对']
COLORS = ['#64748B','#E18A2F','#9258B5','#17977C']
POLICY = {'error':'初判错误规则','gain':'修改收益规则'}


def read(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def iv(r,k): return int(r[k])
def fv(r,k): return float(r[k])
def pct(v): return f'{v*100:.2f}%'
def find(rows,**conditions): return next(r for r in rows if all(r[k]==v for k,v in conditions.items()))
def mdtable(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)


def stage_plot(ax, rows, labels, title):
    left = np.zeros(len(rows))
    for stage,label,col in zip(STAGES,LABELS,COLORS):
        values=np.array([100*fv(r,stage)/fv(r,'first_wrong') for r in rows])
        ax.barh(range(len(rows)),values,left=left,color=col,label=label,height=.6)
        for i,v in enumerate(values):
            if v>=6:
                ax.text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',color='white',fontsize=10)
        left+=values
    ax.set_yticks(range(len(rows)),labels)
    ax.invert_yaxis()
    ax.set_xlim(0,100)
    ax.set_xlabel('占小部件初判错点的比例（%）')
    ax.set_title(title,pad=13)
    ax.spines[['top','right']].set_visible(False)


def figures(summary,costs,sensitivity,cp):
    fig,axs=plt.subplots(1,2,figsize=(14,4.2),constrained_layout=True)
    for ax,scope,title in [(axs[0],'all','全部1,867物体：描述性统计'),(axs[1],'audit','原368物体留出子集：后续诊断')]:
        rows=[find(summary,scope=scope,policy=policy,stratum='small_parts') for policy in ['error','gain']]
        stage_plot(ax,rows,[POLICY[p] for p in ['error','gain']],title)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(HERE/'01_小部件错点去向.png',dpi=170)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    keys=['initial_wholly_missed_instances','wholly_missed_any_candidate','wholly_missed_any_correct_proposal','wholly_missed_any_recovered','wholly_missed_recovered_half']
    labels=['初判整块漏掉','至少有点被选中','至少有正确建议','最后至少找回1点','最后找回至少一半']
    for ax,scope,title in [(axs[0],'all','全部数据：165个整块漏检小部件'),(axs[1],'audit','留出子集：33个整块漏检小部件')]:
        row=find(summary,scope=scope,policy='gain',stratum='small_parts')
        bars=ax.barh(range(5),[iv(row,k) for k in keys],color=['#94A3B8','#64748B','#E18A2F','#17977C','#116B58'])
        ax.bar_label(bars,padding=5)
        ax.set_yticks(range(5),labels)
        ax.invert_yaxis()
        ax.set_xlim(0,max(iv(row,k) for k in keys)*1.17)
        ax.set_title(title)
        ax.set_xlabel('部件实例数；采用修改收益规则')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'02_整块漏检部件的恢复.png',dpi=170)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5.5),constrained_layout=True)
    keys=['small_recovered','small_right_to_wrong','added_fp_to_small','removed_fp_from_small']
    labels=['小部件真点：错改对','小部件真点：对改错','其他点：新增错标为小部件','其他点：撤回原有小部件误标']
    y=np.arange(4)
    for policy,offset,col in [('error',-.18,'#4F74A5'),('gain',.18,'#C87332')]:
        row=find(costs,scope='audit',policy=policy)
        bars=ax.barh(y+offset,[iv(row,k) for k in keys],height=.32,color=col,label=POLICY[policy])
        ax.bar_label(bars,padding=4)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,650)
    ax.set_xlabel('点数（事件类别可涉及同一点，不应直接全部相加）')
    ax.set_title('原留出子集：修回真实小部件，也可能扩大错误标签范围')
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'03_修正与误改代价.png',dpi=170)
    plt.close(fig)
    rows=sorted([r for r in cp if r['scope']=='audit' and r['policy']=='gain' and r['stratum']=='small_parts' and iv(r,'first_wrong')],key=lambda r:iv(r,'first_wrong'),reverse=True)[:12]
    fig,ax=plt.subplots(figsize=(12,7),constrained_layout=True)
    stage_plot(ax,rows,[f"{r['category']} Part{r['part']}  n={r['part_instances']}，错{r['first_wrong']}点" for r in rows],
        '按类别与部件拆分：小部件错点去向（留出子集，按错点数取前12组）')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=4,frameon=False)
    fig.savefig(HERE/'04_类别部件失败分解.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(15,4.8),constrained_layout=True)
    for ax,scope,title in [(axs[0],'all','全部数据'),(axs[1],'audit','原留出子集')]:
        rows=[find(sensitivity,scope=scope,policy='gain',stratum='small_parts',exclusion=e) for e in ['none','exclude_Table49','exclude_Table']]
        stage_plot(ax,rows,['全部小部件','去掉Table Part49','去掉所有Table'],title+'：检查桌子是否主导结论')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(HERE/'05_排除桌子后的敏感性.png',dpi=170)
    plt.close(fig)


def make_cases(parts):
    small=[p for p in parts if p['policy']=='gain' and p['partition']=='audit' and p['small']=='True']
    cases=[]
    def add(row,reason):
        cases.append(dict(object_id=row['object_id'],category=row['category'],part=iv(row,'part'),reason=reason,row=row))
    add(next(p for p in small if p['object_id']=='03790512/89aa8433ae3b9a197395d58407f193ba' and p['part']=='34'),'小部件完全没进入候选区')
    add(max(small,key=lambda p:iv(p,'proposal_wrong')),'全部真点被选中，但没有正确建议')
    add(max(small,key=lambda p:iv(p,'correct_proposal_rejected')),'正确建议被接受规则拒绝')
    good=[p for p in small if iv(p,'right_to_wrong')==0 and iv(p,'added_fp')==0]
    add(max(good,key=lambda p:iv(p,'recovered')),'部分小部件得到干净修正')
    add(max(small,key=lambda p:iv(p,'added_fp')),'召回提高，同时出现大量假阳性')
    absent=[p for p in parts if p['policy']=='gain' and p['partition']=='audit' and p['newly_activated_absent']=='True']
    add(next(p for p in absent if p['category']=='Earphone'),'GT中没有该部件，却新增了这个标签')
    manifest=json.loads((HERE/'diagnostic_traces/manifest.json').read_text())
    entries={e['object_id']:e for e in manifest['objects']}
    (HERE/'cases').mkdir(exist_ok=True)
    for i,case in enumerate(cases,1):
        e=entries[case['object_id']]
        with np.load(SOURCE/'cache'/e['cache_file']) as a:
            d={k:a[k] for k in a.files}
        with np.load(HERE/'diagnostic_traces'/e['file']) as a:
            tr={k:a[k] for k in a.files}
        p,g,f,q=d['points'],d['truth'],d['first'],d['proposal']
        z=tr['final_gain'];s=tr['selected'];code=tr['stage_gain'];target=case['part'];gt=g==target
        az,el=np.deg2rad(25),np.deg2rad(12)
        u=p[:,0]*np.cos(az)+p[:,2]*np.sin(az)
        v=p[:,1]*np.cos(el)+(-p[:,0]*np.sin(az)+p[:,2]*np.cos(az))*np.sin(el)
        palette={part:col for part,col in zip(d['allowed'],['#2563EB','#F07D16','#16A563','#A855F7','#D82D51','#7891A9'])}
        fig,axs=plt.subplots(2,3,figsize=(13,8),layout='constrained')
        for ax,pred,title in zip(axs[0],[g,f,z],['真实标签 GT','XYZ初判','修改收益规则后的结果']):
            ax.scatter(u,v,c=[palette[x] for x in pred],s=7,alpha=.8,linewidths=0)
            ax.set_title(title)
        titles=['目标部件真点：蓝=选中，橙=未选中','目标部件初判错点：四个阶段','目标部件：绿=找回/保留，橙=漏掉，紫=误收']
        for ax,title in zip(axs[1],titles):
            ax.scatter(u,v,c='#D8E0E9',s=5,alpha=.45,linewidths=0)
            ax.set_title(title,fontsize=9)
        for mask,col in [(gt&~s,'#E18A2F'),(gt&s,'#2563EB')]:
            axs[1,0].scatter(u[mask],v[mask],c=col,s=19,linewidths=0)
        for k,col in enumerate(COLORS,1):
            mask=gt&(code==k)
            axs[1,1].scatter(u[mask],v[mask],c=col,s=22,linewidths=0)
        fixed_or_kept=gt&(z==target)
        missing=gt&(z!=target)
        fp=(~gt)&(z==target)
        for mask,col in [(missing,'#E18A2F'),(fp,'#A445BD'),(fixed_or_kept,'#17977C')]:
            axs[1,2].scatter(u[mask],v[mask],c=col,s=18,linewidths=0)
        if not gt.any():
            axs[1,0].text(.5,.04,'GT没有此部件',transform=axs[1,0].transAxes,ha='center',color='#A445BD')
            axs[1,1].text(.5,.04,'无此部件真点可做阶段分解',transform=axs[1,1].transAxes,ha='center',fontsize=9)
        handles=[Line2D([0],[0],marker='o',linestyle='',color=col,label=label) for col,label in zip(COLORS,LABELS)]
        fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=9,frameon=False)
        for ax in axs.ravel():
            ax.set_aspect('equal')
            ax.axis('off')
            ax.margins(.06)
        row=case['row']
        header=f"{case['category']} Part{target}｜{case['reason']}\nGT {row['gt_points']}点；初判正确{row['first_tp']} → 最终正确{row['final_tp']}；假阳性{row['first_fp']} → {row['final_fp']}"
        fig.suptitle(header,fontsize=13)
        filename=f'cases/{i:02d}_{case["category"]}_Part{target}.png'
        fig.savefig(HERE/filename,dpi=160)
        plt.close(fig)
        case['file']=filename
        case['posthoc_selection']=True
    (HERE/'selected_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    return cases


def report(summary,costs,sensitivity,cp,cases):
    allsmall=find(summary,scope='all',policy='gain',stratum='small_parts')
    audit=find(summary,scope='audit',policy='gain',stratum='small_parts')
    whole=find(summary,scope='audit',policy='gain',stratum='wholly_missed_small_parts')
    err=find(summary,scope='audit',policy='error',stratum='small_parts')
    ac=find(costs,scope='audit',policy='gain')
    ec=find(costs,scope='audit',policy='error')
    whole_table49 = {scope: find(cp,scope=scope,policy='gain',stratum='wholly_missed_small_parts',category='Table',part='49')['part_instances'] for scope in ['all','audit']}
    stage_table=mdtable(['小部件初判错点的去向','全部1,867物体','原368物体留出子集'],[
        [label,f"{r1:,}（{r1/iv(allsmall,'first_wrong')*100:.2f}%）",f"{r2:,}（{r2/iv(audit,'first_wrong')*100:.2f}%）"]
        for label,k in zip(LABELS,STAGES) for r1,r2 in [(iv(allsmall,k),iv(audit,k))]])
    whole_table=mdtable(['观察项','全部数据','原留出子集'],[
        [label,allsmall[k],audit[k]] for label,k in [
            ('初判整块漏掉的小部件','initial_wholly_missed_instances'),('至少有一个真点进入候选区','wholly_missed_any_candidate'),
            ('候选区至少有一个正确建议','wholly_missed_any_correct_proposal'),('最后至少找回一个真点','wholly_missed_any_recovered'),
            ('最后找回至少一半真点','wholly_missed_recovered_half')]])
    cp_rows=sorted([r for r in cp if r['scope']=='audit' and r['policy']=='gain' and r['stratum']=='small_parts'],key=lambda r:iv(r,'first_wrong'),reverse=True)
    cp_table=mdtable(['类别/部件','小部件实例数','初判错点','没选中','建议仍错','正确被拒','改对','另有对改错'],[
        [f"{r['category']} Part{r['part']}",*[r[k] for k in ['part_instances','first_wrong',*STAGES,'right_to_wrong']]] for r in cp_rows])
    sens_rows=[find(sensitivity,scope=scope,policy='gain',stratum='small_parts',exclusion=exclude) for scope in ['all','audit'] for exclude in ['none','exclude_Table49','exclude_Table']]
    sens_table=mdtable(['范围','排除项','小部件初判错点','没选中','建议仍错','正确被拒','改对'],[
        ['全部' if r['scope']=='all' else '原留出',{'none':'无','exclude_Table49':'Table Part49','exclude_Table':'全部Table'}[r['exclusion']],r['first_wrong'],
         *[pct(fv(r,k)/fv(r,'first_wrong')) for k in STAGES]] for r in sens_rows])
    cost_table=mdtable(['原留出子集上的指标','初判错误规则','修改收益规则'],[
        [label,ec[k],ac[k]] for label,k in [
            ('小部件真点：错改对','small_recovered'),('小部件真点：对改错','small_right_to_wrong'),
            ('小部件真点：净增加正确点','small_net_correct_points'),('其他真点：新增错标为小部件','added_fp_to_small'),
            ('其他真点：撤回原有小部件误标','removed_fp_from_small'),('小部件假阳性净变化','small_net_added_fp'),
            ('新增小部件假阳性中，来自GT最大部件的点','added_fp_from_largest_to_small'),
            ('其中原本正确、被误改的GT最大部件点','harmful_fp_from_largest_to_small'),
            ('GT缺失标签被新激活的实例数','newly_activated_absent_parts')]])
    policy_table=mdtable(['规则','没选中','建议仍错','正确被拒','改对','对改错','小部件平均IoU'],[
        [POLICY[p],*[r[k] for k in STAGES],r['right_to_wrong'],pct(fv(r,'final_mean_iou'))] for p,r in [('error',err),('gain',audit)]])
    sample_table=mdtable(['范围','物体总数','包含小部件的物体','GT存在小部件实例','小部件GT点','小部件初判错点'],[
        [scope,n,r['objects'],r['part_instances'],r['gt_points'],r['first_wrong']] for scope,n,r in [('全部验证缓存',1867,allsmall),('原接受器留出子集',368,audit)]])
    snippets=[]
    for i,c in enumerate(cases,1):
        r=c['row']
        text=f"### 案例{i}：{c['category']} Part{c['part']}——{c['reason']}\n\n物体ID：`{c['object_id']}`。GT {r['gt_points']}点；初判正确{r['first_tp']}点，最终正确{r['final_tp']}点；该标签假阳性{r['first_fp']}→{r['final_fp']}。"
        if iv(r,'gt_points'):
            text+=f"四种去向：没选中{r['not_selected']}、建议仍错{r['proposal_wrong']}、正确被拒{r['correct_proposal_rejected']}、成功改对{r['recovered']}。另有{r['right_to_wrong']}个原本正确真点被改错。"
        if i==5:
            text+='该例说明召回增加不能单独视为识别成功，错误扩大标签范围也会抬高召回。'
        snippets.append(text+f"\n\n![{c['reason']}]({c['file']})")
    report=f'''# 小部件二判失败阶段分析

日期：2026-11-18。基于已有冻结模型预测的事后诊断；没有训练模型、改阈值或读取测试集。

## 先看结论

**在当前“XYZ初判＋法向量模型提供另一份答案”的方案中，最突出的总体困难是：位置已经进入候选区，第二份答案仍然错误。** 原留出子集的小部件错点中，这种情况占62.04%；没有选中的占19.16%；有正确建议却被拒绝的占2.31%；成功改对占16.48%。

但不能把这一结论直接推广到所有类别：Table Part49贡献了许多整块漏检。排除它后，原留出子集的建议错误仍最多（41.60%），而全量数据中漏选39.23%、建议错误36.05%，两者接近。**下一步应优先检验更好的小部件答案来源，同时保留针对摩托等部件的选点实验；继续微调接受阈值的优先级较低。**

## 1. 分析对象与统计口径

{sample_table}

- 每物体2048个采样点，沿用原来的有放回采样。本文点数为评测输入点数，可能重复，不等同于原始点云的独立XYZ数量。
- 小部件按每个物体的GT定义：`0 < 部件GT点数 / 2048 ≤ 5%`，即1至102点。同一Part在另一个物体中可能不是小部件。GT只用于事后统计，不作为候选或接受器输入。
- “部件实例”指一个物体中的一个GT部件，不是物体数。例如同一摩托车可以含多个小部件。
- 每物体原XYZ最大类别概率最低的409点进入候选区。模型、候选区、接受器和阈值全部沿用11月16日版本；这里只重新拆解结果。
- 全量包括接受器拟合1131物体、阈值选择368物体、原留出368物体。全量只作描述，不能当作新测试成绩。分别统计四个范围，主结论同时检查原留出子集。
- 原留出子集已在上一轮看过，且整个验证集曾参与骨干权重选择；本报告没有新增独立测试证据。
- 主文以“修改收益规则”为例，同时完整输出“初判错误规则”对照，避免只挑一种有利规则。

## 2. 初判错点卡在哪一步

只从XYZ最初预测错误的小部件真点出发，按顺序分为四种互斥、穷尽的情况：

1. **没进入候选区**：没有机会被当前流程修改。
2. **进入后建议仍错**：法向量模型的top-1标签仍不等于GT，既包括两个模型给出同一个错误标签，也包括给出另一个错误标签。
3. **正确建议被拒绝**：建议标签等于GT，但接受器未采用。
4. **成功改对**：正确建议被采用。

四类之和严格等于初判错误数。“对改错”从原本正确点出发，另行统计，不能塞进这四类。

{stage_table}

![小部件错点去向](01_小部件错点去向.png)

在原留出子集中，1,341个小部件错点已有1,084个被选中，覆盖率80.84%。其中832点没有正确建议，252点有正确建议；252点中采用221点、拒绝31点。832个建议仍错的点又分为：712点两个模型给出同一个错误标签，120点换成另一个错误标签。

因此当前情况并非“接受器把大量现成的正确答案挡住了”。即使接受器完美选择，固定候选与固定建议最多也只能修正252/1,341=18.79%的小部件初判错误；这个参考需要GT，不能部署。

### 两种接受规则是否改变这个判断

{policy_table}

两者的“没选中”和“建议仍错”完全相同，因为这两步发生在接受规则之前。收益规则比错误规则多救回6个小部件真点，同时多改坏15个，真实小部件点的净收益反而少9个。

## 3. 整个小部件都没认出来时，能否救回

这里将“整块漏检”定义为：GT中部件存在，但XYZ在该部件真点上一个都没预测对。它和“完全没有预测这个标签”不同：有时标签被预测在了错误位置。全量165个整块漏检小部件中，155个没有任何初判该标签；其余10个有标签但都落错位置。原留出33个均没有初判该标签。

{whole_table}

![整块漏检小部件的恢复](02_整块漏检部件的恢复.png)

原留出的33个整块漏检小部件共有665个真点，536点进入候选区（80.60%），却仅13点得到正确建议，最后采用4点，分布在2个部件实例中。**“救回2个”仅指至少找回1点，不是成功恢复结构；没有一个恢复到一半真点。**

全量165个整块漏检实例中有{whole_table49['all']}个Table Part49；原留出33个中有{whole_table49['audit']}个。因此，整块漏检的数量和恢复困难主要由Table Part49贡献。其他部件样本较少，应结合分部件表阅读，不能把165个看成165种独立结构的证据。

### 如果把所有点都交给同一个法向量模型，会怎样

利用缓存中候选区外的完整预测作事后检查：原留出小部件错点中，法向量模型在全部位置一共能给出306个正确top-1答案（22.82%），当前候选区内有252个；漏选还损失54个正确答案。

对33个整块漏检小部件的665个真点，法向量模型在所有位置也只给出30个正确答案（4.51%），其中13个在当前候选区。**即使扩大到所有点，同一模型仍然无法提供多数正确答案。** 这只约束该法向量模型的top-1建议，不代表其他模型、top-k候选或新信息没有潜力；也不等于真实扩大候选后的可部署效果。

## 4. 哪些类别与部件卡在哪一步

下表只统计原留出子集中、在具体物体内满足≤5%的部件实例。没有出现在表中的类别，可能没有满足该定义的GT部件，不能解释为没有错误。“错点四类”之和等于初判错点；最后一列另外统计原本正确但被改坏的真点。

{cp_table}

![类别部件失败分解](04_类别部件失败分解.png)

- **Table Part49**：27个小部件实例，共502个真点全部初判错误；483个点进入候选区后仍没有正确建议，最终一个也未恢复。它是当前答案来源明显不足的代表。
- **Motorbike Part31**：118个初判错点中，69点没进入候选区，漏选较突出；不能用总体结论忽略这一类问题。
- **Motorbike Part34**：80个初判错点，44点漏选，33点建议仍错，3点改对，存在两个环节的限制。
- **Car Part9**：40个初判错点中，10个正确建议被拒绝；该组接受规则也值得单独检查，但样本仅5个部件实例。

### 桌子是否主导了总体结论

{sens_table}

![排除桌子后的敏感性](05_排除桌子后的敏感性.png)

表中按点数加权。另外按每个“初判至少错1点的小部件实例”等权平均，原留出全部小部件的建议错误比例67.72%，排除Table Part49后52.51%。这说明答案质量问题不完全由一个较大的错误点群造成，但不同分组的主次顺序有差异。

这些排除统计是事后敏感性分析，不是为了删除难例、重新报告一个更好的成绩。各范围的完整结果见`sensitivity_summary.csv`，不据此调参。

## 5. 修回小部件的同时，付出了什么代价

{cost_table}

![修正与误改代价](03_修正与误改代价.png)

收益规则让小部件真点正确数从2,358增至2,513，召回率从63.75%增至67.94%。但对应标签的假阳性也从2,914增至3,075，精确率仅从44.73%增至44.97%。因此召回提升需要和错误扩张一起看。

“新增错标为小部件”按目标标签统计：549个原本不属于该目标部件的点，被新改成它的标签；其中268个来自该物体GT点数最多的部件，258个还是原本预测正确的最大部件点。不能把549和66直接相加当作全部误改数，同一点可能同时属于某个小部件的真点，又是另一个小部件的假阳性。

如果直接放开接受规则，把候选区建议全部采用，小部件真点可多修正31个，但还会额外改坏56个原本正确的小部件真点。这说明接受规则仍有保护作用，不能由“拒绝的正确点较少”推断接受器可以去掉。

原留出子集中，185个“GT不含且初判未预测”的合法部件实例中有2个被新激活（1.08%），分别是Earphone Part18与Rocket Part42，总计79个新假阳性点；另消除了3个已有的缺失标签误预测。这一指标包含所有GT缺失部件，不限于GT存在的小部件。其对mIoU的特殊影响已在上一轮报告解释。

全量收益规则修回762个小部件真点、改坏364个，净增加398个正确点；小部件假阳性净减少256个，与原留出子集的增加161个方向不同。全量包含拟合、阈值选择数据，不能用全量的较好代价覆盖留出子集问题；分区和类别构成都可能影响结果。

## 6. 真实点云案例

以下案例全部来自原留出子集，事后挑选只为解释现象，发生率以上面的全量表为准。上排是真实分割结果，下排突出目标部件真点、错点阶段与最终假阳性；颜色和视角在同一案例内保持一致。图中的部件位置来自GT，不能作为实际推理输入。

{chr(10).join(snippets)}

## 7. 下一项实验应该怎么选

1. **优先检查如何给出更好的小部件答案。** 当前法向量模型与XYZ常给出相同错误，继续调接受阈值无法产生新答案。下一项可先做成本低的诊断：正确标签在现有概率分布的top-2/top-3中是否出现；若仍没有，再训练带候选区域周边信息与整体物体特征的轻量二判模型。
2. **并行保留针对性选点对照，但不盲目扩大候选。** Motorbike Part31/34等组确有大量漏选，可在相同候选预算下比较低置信度、模型分歧和扰动不稳定性。所有选点信号必须在推理时可获得；GT只用于核对覆盖率。
3. **把小部件召回与假阳性同时设为评价目标。** 除IoU外，固定报告整块漏检部件的至少1点/至少50%恢复率、小部件真点对改错、主体→小部件假阳性和不存在部件误激活。避免只把小标签预测得更多就认作成功。
4. **不继续在已看过的留出子集上调规则再宣称泛化改进。** 本轮完成诊断后，后续方法的拟合与选择沿用开发数据；预先固定实验和评价口径后，再作独立验证。稀有类别需要更多物体才能可靠比较。

当前数据支持的是两个明确障碍：固定建议不足，以及特定部件漏选；尚不能据此证明其根因必然是语义缺失、数据少或邻域太小。这些是后续实验要检验的机制。

## 文件与复核

- `stage_summary.csv`：全量/拟合/阈值选择/原留出 × 两规则 × 全部GT存在部件/小部件/整块漏检小部件。
- `category_summary.csv`、`category_part_summary.csv`：按类别与类别/部件拆分。
- `per_object.csv`、`per_object_part.csv`：逐物体、逐物体部件明细。
- `wholly_missed_small_parts.csv`：整块漏检实例清单；`absent_label_changes.csv`：GT缺失标签新增/清除记录。
- `cost_summary.csv`：修正、误改、假阳性、主体误改与缺失标签代价。
- `sensitivity_summary.csv`：排除Table Part49、排除全部Table及部件等权统计。
- `diagnostic_traces/`：全量逐点阶段编码、候选掩码、两规则接受掩码及最终结果；manifest保留对象ID与原缓存路径。
- `diagnosis_protocol.json`、`source_cache_hashes.csv`：统计定义、原阈值、分区说明及全部输入缓存哈希。
- `verification.json`：从原始数组独立重算13,158行部件记录，复核3,734组对象/规则逐点结果；与上一轮阈值选择及原留出指标一致，类别拆分汇总守恒。原模型、阈值与协议未修改。

复现顺序：`python analyze_stages.py` → `python verify_stages.py` → `python make_report.py`。只读取现有缓存和冻结接受器，不需要GPU、不重训骨干。
'''
    (HERE/'小部件二判失败阶段分析.md').write_text(report,encoding='utf-8')
    (HERE/'README.md').write_text('''# 小部件二判失败阶段分析（2026-11-18）

首先阅读[分析报告](小部件二判失败阶段分析.md)，其中包含总体结论、分部件表、敏感性分析及6组真实点云案例。

主结果为原368物体留出子集；1,867物体全量是包含拟合与阈值选择数据的描述性统计。全部诊断发生在冻结预测、冻结阈值上，不是新模型性能验证。

原始预测位于相邻`fixed_proposal_20261116/cache`；脚本按相对路径读取，不修改源文件。

复现：依次运行`python analyze_stages.py`、`python verify_stages.py`、`python make_report.py`。需要NumPy、SciPy和Matplotlib；绘图使用Windows微软雅黑字体。

逐点阶段码：0=初判正确，1=未选中，2=已选中但建议仍错，3=正确建议被拒绝，4=成功改对。

CSV采用UTF-8 BOM编码。比例列以0到1表示；空值代表分母为0，不作为0处理。部件GT不存在时的IoU沿用原评测约定：预测也不存在则为1，否则为0。
''',encoding='utf-8')


def main():
    assert json.loads((HERE/'verification.json').read_text())['all_passed']
    summary,costs,sensitivity,cp,parts=[read(n) for n in ['stage_summary.csv','cost_summary.csv','sensitivity_summary.csv','category_part_summary.csv','per_object_part.csv']]
    figures(summary,costs,sensitivity,cp)
    cases=make_cases(parts)
    report(summary,costs,sensitivity,cp,cases)
    print(json.dumps(dict(report=str(HERE/'小部件二判失败阶段分析.md'),cases=len(cases),summary_figures=5),ensure_ascii=False))


if __name__=='__main__':
    main()
