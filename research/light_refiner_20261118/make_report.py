"""Readable experimental report with guarded primary results and honest diagnostics."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
COLORS={'XYZ':'#94A3B8','A':'#4F74A5','B':'#D18A3D','C':'#209C88'}


def read(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def find(rows,**conditions):return next(r for r in rows if all(r[k]==v for k,v in conditions.items()))
def f(r,k):return float(r[k])
def i(r,k):return int(r[k])
def pct(v):return f'{100*v:.2f}%'
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)


def plots(summary,rank,baseline):
    fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for v in ['A','B','C']:
        rows=read(f'models/{v}/training_curve.csv');x=[i(r,'epoch') for r in rows]
        for ax,key in zip(axs.ravel(),['train_weighted_ce','dev_small_mean_iou','dev_instance_miou','dev_class_miou']):
            ax.plot(x,[f(r,key)*(1 if key=='train_weighted_ce' else 100) for r in rows],label=v,color=COLORS[v])
    for ax,title in zip(axs.ravel(),['训练集加权交叉熵','开发集：小部件平均IoU（%）','开发集：Instance mIoU（%）','开发集：Class mIoU（%）']):
        ax.set_title(title);ax.set_xlabel('训练轮次');ax.spines[['top','right']].set_visible(False)
    for ax,key,offset in [(axs[0,1],'small_mean_iou',0),(axs[1,0],'instance_miou',.002),(axs[1,1],'class_miou',.005)]:
        ax.axhline(100*baseline[key],color='#64748B',ls='--',label='XYZ初判')
        if offset:ax.axhline(100*(baseline[key]-offset),color='#C62846',ls=':',label='保留条件下限')
    axs[0,0].legend(ncol=3,frameon=False);axs[1,0].legend(frameon=False);axs[1,1].legend(frameon=False)
    fig.suptitle('三个小纠错头：相同训练预算；曲线包含未通过保留条件的训练轮次')
    fig.savefig(HERE/'01_训练曲线.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    rows=[find(summary,split='test',variant='XYZ',policy='keep')]+[find(summary,split='test',variant=v+'_final',policy='raw') for v in ['A','B','C']]
    for ax,key,title in zip(axs,['instance_miou','class_miou','small_mean_iou'],['Instance mIoU','Class mIoU','GT存在小部件：平均IoU']):
        bars=ax.bar(range(4),[100*f(r,key) for r in rows],color=[COLORS[v] for v in ['XYZ','A','B','C']])
        ax.bar_label(bars,fmt='%.2f',padding=4);ax.set_xticks(range(4),['XYZ','A末轮','B末轮','C末轮']);ax.set_title(title);ax.set_ylim(0,100)
        ax.set_ylabel('%');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('测试集：固定第24轮权重的诊断结果（不替代预设条件选出的主结果）')
    fig.savefig(HERE/'02_末轮权重诊断.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,key,title in zip(axs,['instance_miou','class_miou','small_mean_iou'],['Instance mIoU','Class mIoU','小部件平均IoU']):
        base=find(summary,split='test',variant='XYZ',policy='keep')
        ax.axhline(100*f(base,key),color='#64748B',ls='--',label='XYZ初判')
        values=[100*f(base,key)]
        for j,v in enumerate(['A','B','C']):
            raw=find(summary,split='test',variant=v+'_final',policy='raw');conf=find(summary,split='test',variant=v+'_final',policy='confidence')
            a,b=100*f(raw,key),100*f(conf,key);values.extend([a,b])
            ax.plot([j,j],[a,b],color='#C8D1DC',lw=2)
            ax.scatter([j],[a],color='#94A3B8',s=60,label='直接覆盖' if j==0 else None,zorder=3)
            ax.scatter([j],[b],color='#17977C',marker='s',s=60,label='置信度筛选' if j==0 else None,zorder=3)
            ax.annotate(f'{a:.2f}',(j,a),xytext=(7,-8),textcoords='offset points',fontsize=10,color='#53677E')
            ax.annotate(f'{b:.2f}',(j,b),xytext=(7,6),textcoords='offset points',fontsize=10,color='#116B58')
        spread=max(values)-min(values);pad=max(.3,spread*.25)
        ax.set_ylim(min(values)-pad,max(values)+pad);ax.set_xlim(-.35,2.6)
        ax.set_xticks(range(3),['A末轮','B末轮','C末轮']);ax.set_title(title);ax.set_ylabel('%');ax.spines[['top','right']].set_visible(False)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('同一第24轮权重：加入固定置信度筛选后的测试变化（预设次要对照）')
    fig.savefig(HERE/'05_置信度筛选对照.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,split in zip(axs,['audit','test']):
        x=np.arange(3)
        rs=[find(summary,split=split,variant=v+'_final',policy='raw') for v in ['A','B','C']]
        b1=ax.bar(x-.18,[i(r,'small_wrong_to_right') for r in rs],width=.36,label='小部件真点：错改对',color='#17977C')
        b2=ax.bar(x+.18,[i(r,'small_right_to_wrong') for r in rs],width=.36,label='小部件真点：对改错',color='#CE5869')
        ax.bar_label(b1,padding=3);ax.bar_label(b2,padding=3);ax.set_xticks(x,['A末轮','B末轮','C末轮'])
        ax.set_title('原留出子集' if split=='audit' else '测试集');ax.set_ylabel('点数');ax.spines[['top','right']].set_visible(False)
    axs[0].legend(frameon=False);fig.suptitle('原本错误的小部件点能否修回，同时会损失多少正确小部件点')
    fig.savefig(HERE/'03_小部件修正与误改.png',dpi=170);plt.close(fig)
    rows=[find(rank,scope='audit',model='XYZ',stratum='small_errors',region='all',group_type='legal_part_count',group=k) for k in ['3','4','6']]
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');left=np.zeros(3)
    for key,label,col in [('rank2','正确标签排第2','#4F74A5'),('rank3','正确标签排第3','#D18A3D'),('rank4plus','正确标签排第4或以后','#CE5869')]:
        value=np.array([100*f(r,key)/f(r,'first_wrong_points') for r in rows]);ax.barh(range(3),value,left=left,label=label,color=col)
        for j,v in enumerate(value):
            if v>8:ax.text(left[j]+v/2,j,f'{v:.1f}%',ha='center',va='center',color='white')
        left+=value
    ax.set_yticks(range(3),[f"合法部件{r['group']}个；初判错{r['first_wrong_points']}点" for r in rows]);ax.invert_yaxis();ax.set_xlim(0,100)
    ax.set_xlabel('小部件初判错点的比例（%）');ax.set_title('XYZ中正确答案排在哪里？原留出子集，按合法部件数分开统计')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,frameon=False)
    fig.savefig(HERE/'04_概率排名.png',dpi=170,bbox_inches='tight');plt.close(fig)


def cases(parts,policy='raw'):
    rows={v:[r for r in parts if r['split']=='audit' and r['variant']==v+'_final' and r['policy']==policy] for v in ['A','B','C']}
    lookup={v:{(r['object_id'],r['part']):r for r in rs} for v,rs in rows.items()}
    cs=[r for r in rows['C'] if r['small']=='True' and i(r,'gt')>=15]
    chosen=[];used=set()
    def add(pool,key,reason):
        pool=[r for r in pool if (r['object_id'],r['part']) not in used]
        if not pool:return
        r=max(pool,key=key);used.add((r['object_id'],r['part']));chosen.append((r,reason))
    add(cs,lambda r:f(r,'iou')-f(r,'first_iou'),'C末轮相对XYZ的小部件改善例')
    if policy=='raw':
        add(cs,lambda r:f(lookup['B'][r['object_id'],r['part']],'iou')-f(lookup['A'][r['object_id'],r['part']],'iou'),'加入局部几何后更好的例子（B对A）')
        add(cs,lambda r:f(r,'iou')-f(lookup['B'][r['object_id'],r['part']],'iou'),'加入部件查询后更好的例子（C对B）')
        add([r for r in cs if i(r,'first_tp')==0],lambda r:i(r,'tp')/i(r,'gt'),'原本整块漏检的小部件：实际恢复多少')
        add(cs,lambda r:i(r,'fp')-i(r,'first_fp'),'小部件标签扩大：假阳性代价')
    add([r for r in rows['C'] if r['new_absent']=='True'],lambda r:(r['category']=='Earphone' if policy=='confidence' else False,i(r,'predicted')),'GT缺失部件标签被新增预测')
    source=HERE/'feature_cache/val';meta=json.loads((source/'manifest.json').read_text());entries={e['object_id']:e for e in meta['objects']}
    indices={e['object_id']:j for j,e in enumerate(meta['objects'])};xyz=np.load(source/'points.npy',mmap_mode='r')
    allowed=np.load(source/'allowed.npy',mmap_mode='r')
    first_prob=np.load(source/'prob.npy',mmap_mode='r')
    manifests={v:{e['object_id']:e for e in json.loads((HERE/'traces/audit'/f'{v}_final'/'manifest.json').read_text())['objects']} for v in ['A','B','C']}
    output=[];(HERE/'cases').mkdir(exist_ok=True)
    for j,(r,reason) in enumerate(chosen,1):
        identity=r['object_id'];part=i(r,'part');index=indices[identity]
        labels={}
        for v in ['A','B','C']:
            with np.load(HERE/'traces/audit'/f'{v}_final'/manifests[v][identity]['file']) as a:
                labels[v]=a['proposal'].copy();g=a['truth'].copy();first=a['first'].copy()
                if policy=='confidence':
                    idx=a['candidate_idx'].astype(int);keep=a['proposal_confidence']>=np.asarray(first_prob[index,idx]).max(-1)
                    labels[v]=first.copy();labels[v][idx[keep]]=a['proposal'][idx[keep]]
        point=np.asarray(xyz[index]);az,el=np.deg2rad(25),np.deg2rad(12)
        u=point[:,0]*np.cos(az)+point[:,2]*np.sin(az)
        v=point[:,1]*np.cos(el)+(-point[:,0]*np.sin(az)+point[:,2]*np.cos(az))*np.sin(el)
        legal=allowed[index];legal=legal[legal>=0];palette={p:c for p,c in zip(legal,['#2563EB','#F07D16','#16A563','#A855F7','#D82D51','#7891A9'])}
        fig,axs=plt.subplots(2,5,figsize=(18,7.5),layout='constrained')
        preds=[g,first,labels['A'],labels['B'],labels['C']];names=['GT','XYZ',*([v+'筛选后' for v in ['A','B','C']] if policy=='confidence' else ['A末轮','B末轮','C末轮'])]
        target=g==part
        for k,(pred,name) in enumerate(zip(preds,names)):
            axs[0,k].scatter(u,v,c=[palette[p] for p in pred],s=5,linewidths=0,alpha=.85);axs[0,k].set_title(name)
            ax=axs[1,k];ax.scatter(u,v,c='#D5DFE9',s=4,alpha=.45,linewidths=0)
            if k==0:
                ax.scatter(u[target],v[target],c='#CE5869',s=17,linewidths=0)
                ax.set_title(f'Part{part}真实点\n{target.sum()}',fontsize=10)
            else:
                tp=target&(pred==part);fn=target&(pred!=part);fp=(~target)&(pred==part)
                expected=r if k==1 else lookup[['A','B','C'][k-2]][identity,str(part)]
                assert int(tp.sum())==i(expected,'first_tp' if k==1 else 'tp')
                assert int(fp.sum())==i(expected,'first_fp' if k==1 else 'fp')
                for mask,col in [(fn,'#E18A2F'),(fp,'#A445BD'),(tp,'#17977C')]:ax.scatter(u[mask],v[mask],c=col,s=15,linewidths=0)
                ax.set_title(f'正确 {tp.sum()}\n假阳性 {fp.sum()}',fontsize=10)
        for ax in axs.ravel():ax.axis('off');ax.set_aspect('equal');ax.margins(.07)
        handles=[Line2D([0],[0],marker='o',linestyle='',color=c,label=l) for c,l in [('#CE5869','GT目标部件'),('#17977C','预测正确真点'),('#E18A2F','漏掉的真点'),('#A445BD','误收其他点')]]
        fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False)
        fig.suptitle(f"{r['category']} Part{part}｜{reason}｜{'置信度筛选' if policy=='confidence' else '直接覆盖'}",fontsize=14)
        filename=f'cases/{policy}_{j:02d}_{r["category"]}_Part{part}.png';fig.savefig(HERE/filename,dpi=155);plt.close(fig)
        output.append(dict(object_id=identity,category=r['category'],part=part,reason=reason,file=filename,policy=policy,posthoc_selection=True,
            gt=i(r,'gt'),first_tp=i(r,'first_tp'),first_fp=i(r,'first_fp'),
            variants={v:{key:lookup[v][identity,str(part)][key] for key in ['tp','fp','iou','recovered','harm']} for v in ['A','B','C']}))
    return output


def report(summary,rank,baseline,examples):
    lock=json.loads((HERE/'locked_models.json').read_text());selected=lock['selected_variant']
    query_diagnosis=json.loads((HERE/'query_branch_diagnosis.json').read_text())
    info={v:json.loads((HERE/'models'/v/'complete.json').read_text()) for v in ['A','B','C']}
    actual=[v for v in info if info[v]['selected_epoch']>0]
    intro=(f"按预先固定的开发集条件，A/B/C中有{len(actual)}个版本选到了训练后的权重（{','.join(actual)}）；开发集确定的主版本为{selected}。" if actual else
        'A、B、C均完成24轮训练。新头能提出一些以前两模型都没给出的正确答案，但直接覆盖候选点会产生较多误改。加入预先设定的置信度筛选后，B/C的测试整体与小部件指标同时提高；这是有希望的次要对照，尚未通过完整的开发集组合选择流程。')
    arch_table=table(['版本','结构','新增参数','选中轮次','训练耗时'],[[v,{'A':'初判特征＋小分类器','B':'A＋32近邻局部几何','C':'B＋全物体部件查询'}[v],f"{info[v]['parameters']:,}",info[v]['selected_epoch'],f"{info[v]['seconds']/60:.2f}分钟"] for v in ['A','B','C']])
    def metric_table(split,variants,policy):
        rs=[find(summary,split=split,variant='XYZ',policy='keep')]+[find(summary,split=split,variant=v,policy=policy) for v in variants]
        if split=='audit' and policy=='raw' and variants and variants[0].endswith('_final'):
            with (HERE.parent/'fixed_proposal_20261116/strategy_summary.csv').open(encoding='utf-8-sig') as stream:
                old=find(list(csv.DictReader(stream)),partition='audit',strategy='accept_all_fixed_proposals')
            old=dict(old,variant='原法向量固定建议',small_recall=old['small_micro_recall'],small_precision=old['small_micro_precision'])
            rs.insert(1,old)
        return table(['方法','Instance mIoU','Class mIoU','小部件IoU','小部件召回','小部件精确率','错改对','对改错'],[[r['variant'],*[pct(f(r,k)) for k in ['instance_miou','class_miou','small_mean_iou','small_recall','small_precision']],r['wrong_to_right'],r['right_to_wrong']] for r in rs])
    primary=metric_table('test',['A','B','C'],'raw')
    diagnostic=metric_table('test',[v+'_final' for v in ['A','B','C']],'raw')
    confidence=metric_table('test',[v+'_final' for v in ['A','B','C']],'confidence')
    filtered_cost=table(['末轮＋筛选','小部件错改对','小部件对改错','原整块漏检实例','找回≥1点','找回≥一半','新增GT缺失标签实例'],[
        [v,*[r[k] for k in ['small_wrong_to_right','small_right_to_wrong','initial_wholly_missed_small','wholly_missed_small_any_recovered','wholly_missed_small_half_recovered','new_absent_part_activations']]]
        for v in ['A','B','C'] for r in [find(summary,split='test',variant=v+'_final',policy='confidence')]])
    category_rows=read('evaluation_category.csv')
    cat_table=table(['测试类别','物体数','XYZ mIoU','B末轮＋筛选','B变化/百分点','C末轮＋筛选','C变化/百分点'],[
        [cat,base['objects'],pct(f(base,'instance_miou')),pct(f(b,'instance_miou')),f"{f(b,'delta_pp'):+.2f}",pct(f(c,'instance_miou')),f"{f(c,'delta_pp'):+.2f}"]
        for cat in sorted({r['category'] for r in category_rows if r['split']=='test'})
        for base,b,c in [(find(category_rows,split='test',variant='XYZ',policy='keep',category=cat),find(category_rows,split='test',variant='B_final',policy='confidence',category=cat),find(category_rows,split='test',variant='C_final',policy='confidence',category=cat))]])
    audit=metric_table('audit',[v+'_final' for v in ['A','B','C']],'raw')
    rankrows=[r for r in rank if r['scope']=='audit' and r['model']=='XYZ' and r['stratum']=='small_errors' and r['region']=='all' and r['group_type']=='legal_part_count']
    rank_table=table(['合法部件数','小部件初判错点','正确标签前2名覆盖','前3名覆盖','正确标签平均概率','第一名与GT平均概率差'],[[r['group'],r['first_wrong_points'],pct(f(r,'top2_fraction'))+('（必然）' if int(r['group'])<=2 else ''),pct(f(r,'top3_fraction'))+('（必然）' if int(r['group'])<=3 else ''),pct(f(r,'mean_gt_probability')),pct(f(r,'mean_top1_gt_gap'))] for r in rankrows])
    capability=[]
    for split in ['audit','test']:
        for v in ['A','B','C']:
            raw=find(summary,split=split,variant=v+'_final',policy='raw');oracle=find(summary,split=split,variant=v+'_final',policy='oracle')
            capability.append(['原留出' if split=='audit' else '测试',v,raw['small_instances'],raw['small_beneficial_proposals'],
                raw['small_right_to_wrong'],raw['initial_wholly_missed_small'],raw['wholly_missed_small_any_recovered'],raw['wholly_missed_small_half_recovered'],
                raw['small_added_fp'],raw['small_removed_fp'],raw['new_absent_part_activations'],pct(f(oracle,'small_mean_iou'))])
    cap_table=table(['范围','末轮版本','小部件实例','正确建议点','小部件对改错','原整块漏检','找回≥1点','找回≥一半','新增小部件FP','撤回FP','新激活GT缺失标签','GT理想选择小部件IoU'],capability)
    complementary=read('proposal_complementarity_summary.csv')
    complementary=[find(complementary,variant=v+'_final',stratum='small_parts',exclusion='none') for v in ['A','B','C']]
    complementary_table=table(['末轮版本','两旧模型都错的候选小部件点','新头改对其中多少','原法向量正确建议被新头丢掉多少','新正确建议总数','相对法向量正确建议净变化'],[
        [r['variant'],r['both_old_models_wrong_selected'],r['new_correct_on_both_old_wrong'],r['new_loses_old_normal_correct'],r['new_total_beneficial_proposals'],r['net_beneficial_proposals_vs_normal']] for r in complementary])
    development=[]
    for v in ['A','B','C']:
        curve=read(f'models/{v}/training_curve.csv');best=max(curve,key=lambda r:f(r,'dev_small_mean_iou'))
        development.append([v,best['epoch'],pct(f(best,'dev_small_mean_iou')),pct(f(best,'dev_instance_miou')),pct(f(best,'dev_class_miou')),'是' if best['satisfies_global_guards']=='True' else '否'])
    dev_table=table(['版本','小部件IoU最高轮次','小部件IoU','Instance mIoU','Class mIoU','是否满足整体保留条件'],development)
    base_test=find(summary,split='test',variant='XYZ',policy='keep')
    example_text=[]
    for n,c in enumerate(examples,1):
        text=f"### 案例{n}：{c['category']} Part{c['part']}，{c['reason']}\n\n策略：{'置信度筛选' if c['policy']=='confidence' else '候选直接覆盖'}。物体：`{c['object_id']}`。GT {c['gt']}点，XYZ正确{c['first_tp']}点、假阳性{c['first_fp']}点。"
        text+='；'.join(f"{v}末轮：正确{c['variants'][v]['tp']}、假阳性{c['variants'][v]['fp']}" for v in ['A','B','C'])+'。'
        example_text.append(text+f"\n\n![{c['reason']}]({c['file']})")
    text=f'''# 轻量纠错模型：A/B/C首轮实验

日期：2026-11-18。本轮冻结已有PointNet XYZ骨干，仅训练新增纠错模块；不是丢失的旧PointNet++权重复现。

## 结论与当前状态

**{intro}**

“模型训练完了”和“得到可用改进”需要区分。下文先报告预设规则选出的主结果，再列固定末轮权重的诊断结果，说明模型提出了什么答案、造成了什么代价。没有用测试结果重新挑权重、阈值或版本。

按本轮保留条件没有采用新头，不等于没有小部件收益。需要分别检查：小部件是否确实改善、它能否给出原法向量模型没有的正确答案，以及整体误改是否可以接受。

一个有希望的次要结果是：固定第24轮B权重加“新置信度不低于初判才修改”的规则，测试Instance mIoU为83.82%（XYZ为82.80%）、小部件IoU为41.75%（XYZ为37.15%）。C对应83.76%和42.09%。两者不是根据测试结果挑出的主模型，当前不能据此重新宣称开发集选择已成功。

另一方面，原368物体留出子集上，B/C加筛选后的Class mIoU仍比XYZ低约2.6至2.7个百分点。该子集少数类别仅1个物体，因此总体测试收益不能掩盖这些退化，16类结果与案例需要同时看。

## 1. 完成了哪些工作

- 检查原1,867个验证物体中，正确标签的概率排名、GT概率及第一名与GT的差距，并按合法部件数量和类别拆分。
- 导出12,105个有效训练物体和1,867个验证物体的冻结特征；原验证预测、GT、采样坐标和409个候选位置全部与旧缓存一致。
- 完成A、B、C各24轮训练，骨干参数不更新。模型文件保留在`models/`，包含选中权重、末轮权重与训练日志。
- 用1,499个开发物体选择权重与版本，锁定后再评估原368个留出物体和2,874个测试物体。测试集之前已用于P3评测，不宣称是从未看过的新数据集。
- 导出逐物体、逐部件结果、真实点云案例和独立复核记录。

## 2. 三个模型的实际结构

{arch_table}

A读取冻结模型分类前的128维逐点特征、归一化XYZ、初判合法标签概率和物体类别，经过两层64维MLP，输出50类残差分数，并严格屏蔽该物体不合法的部件标签。

B另外读取候选点的32个几何近邻。输入包含相对XYZ、按邻域半径归一化的相对XYZ和距离，共7维。共享小MLP后使用最大值与平均值池化；没有使用GT来选择邻居，也没有根据邻居多数标签直接覆盖小部件。

C为每个合法部件学习64维查询向量，在全部2,048个点的冻结特征与XYZ上做一次注意力，再与候选点表示匹配。它没有用初判部件掩码限制查询范围，因此初判未预测出来的标签仍有机会被提出；也没有强行要求每个合法部件都存在。查询来自标注训练，不等于语言语义或大模型先验。

所有版本只修改同样的409个低置信度候选点，其余点严格保留初判。最后一层零初始化，训练前输出与XYZ一致。特征为float16缓存，训练计算使用float32；没有重新训练骨干，也没有调用付费模型。

## 3. 数据、训练与权重选择

训练使用官方有效train的12,105个物体；每个物体固定采样2,048点，一轮访问所有物体。本轮没有数据增强或多次重采样。损失是合法部件交叉熵，点权重为`1 + 2×初判是否错误 + 1×是否GT小部件`；GT只用于训练监督与离线评价。

三个版本相同种子42、批量32、AdamW、学习率0.001、余弦衰减到0.0001、24轮。比较是首轮单种子可行性实验，不代表稳定的模型优劣。不同结构参数量与随机初始化不同，不能把一次差值直接解释成严格因果效应。

开发集为原验证集fit+tune共1,499物体。选择条件在训练前写入`protocol.json`：Instance mIoU不得比XYZ下降超过0.2个百分点，Class mIoU不得下降超过0.5个百分点；通过条件后优先选择小部件平均IoU最高的轮次，包含保持初判的epoch0作为备选。

开发集XYZ基线：Instance {pct(baseline['instance_miou'])}、Class {pct(baseline['class_miou'])}、小部件平均IoU {pct(baseline['small_mean_iou'])}。

下表是每个版本开发集小部件IoU最高的轮次，**若未通过整体保留条件，不能将它当作最终采用的改进**：

{dev_table}

![训练曲线](01_训练曲线.png)

原368物体留出子集此前已经看过，整个验证集也曾用于骨干权重选择，所以它只是固定比较子集。测试集在本轮模型与选择规则锁定后才导出特征、运行新头，没有用于本轮训练或选参。历史P3分析已经查看过测试数据，因此不能宣称完全独立于全部项目探索。

## 4. 预设条件选出的主结果

测试集共有{base_test['objects']}个物体，包含{base_test['small_instances']}个GT存在的小部件实例。小部件定义仍为每物体GT点数占比≤5%，统计的是有放回采样的评测点，不等于独立几何点数量。

{primary}

开发集选定的主版本是**{selected}**，不是根据测试表重新挑选。若某版选中轮次为0，该行等价于保持XYZ；它并不表示训练出的模型恰好做出零次修改。

## 5. 固定第24轮权重：答案能力与误改诊断

观察到A开发集部分轮次不能通过条件后，补充记录了一个次要诊断：对A/B/C一律保留固定末轮24权重，查看实际学到的提议。该补充在首次新头留出/测试评测之前锁定，未改变主权重规则，不据此重新挑测试表现较好的训练轮次。

### 测试集，候选点直接采用新提议

{diagnostic}

![末轮权重诊断](02_末轮权重诊断.png)

### 原368物体留出子集，同样的末轮诊断

{audit}

### 同一末轮权重，只在新预测置信度不低于原置信度时修改

这只是预设的简单对照，两个分布的置信度未必可直接比较，不保证筛选到更正确的点，也没有根据测试表现选择阈值。

{confidence}

![置信度筛选对照](05_置信度筛选对照.png)

{cat_table}

筛选后的收益与代价仍需逐项检查：

{filtered_cost}

例如C加筛选后，原255个整块漏检小部件中，29个至少找回1点，只有7个找回至少一半真点。它主要改善了部分小部件分割，尚未解决整块遗漏问题。

完整原留出与测试16类结果见`evaluation_category.csv`。置信度筛选是在训练前列入协议的次要对照；固定末轮快照在首次新头测试之前锁定，但它没有经历本轮“开发集选择权重＋筛选组合”的完整主流程，因此是有希望的后续候选，不在看完测试后改称已选定的最佳方法。

### 小部件的实际恢复与错误扩张

{cap_table}

![小部件修正与误改](03_小部件修正与误改.png)

“正确建议点”是初判错、候选区内新提议正确的点；原始采用策略会把这些点全部修回，但也会改坏正确点。GT理想选择只采用有益建议，完全依赖GT，不能部署；它只诊断固定提议的可利用空间。

“整块漏检”指GT小部件一个真点都没有被初判认对。“找回≥1点”不等于恢复了结构，应同时看≥50%真点恢复、IoU与假阳性。新增小部件FP是其他点被新改成小部件标签，可能与另一个部件的真点损失重叠，不能把所有计数直接相加。

### 对最初问题的直接回答：两份旧答案都错时，新头能否答对

以下都在同一368物体、同一候选区、同一GT小部件上配对比较。原XYZ与法向量模型都错的候选小部件点共832个，不包含原本就有正确法向量建议的252个点。

{complementary_table}

“新增答对”与“丢掉原有正确建议”需要同时看。它只比较正确建议的互补性，还没有扣除原本正确点被改错的代价，不能单独等同于最终分割收益。排除Table Part49和排除全部Table的结果同样保存在`proposal_complementarity_summary.csv`。

### C的查询分支实际贡献了多少

保持C末轮所有权重固定，仅在推理时去掉查询分支的残差分数，与完整C比较。在原留出子集{query_diagnosis['candidate_points']:,}个候选点中，查询分支改变{query_diagnosis['query_changed_labels']:,}个标签（{pct(query_diagnosis['query_changed_fraction'])}），修正{query_diagnosis['query_wrong_to_right']}个、改坏{query_diagnosis['query_right_to_wrong']}个，净增加正确点{query_diagnosis['query_net_correct']}。小部件真点上修正{query_diagnosis['query_fixed_small_true_points']}个、改坏{query_diagnosis['query_harmed_small_true_points']}个。

这是固定模型的推理分支诊断，不是重新训练的结构对照，也未用于挑选权重。注意力平均归一化熵为{query_diagnosis['mean_normalized_attention_entropy']:.4f}（均匀分布为1）；它只描述注意力分布，不能单独解释为是否理解部件语义。完整数值见`query_branch_diagnosis.json`。

## 6. 正确答案在原模型概率中的位置

{rank_table}

![概率排名](04_概率排名.png)

原留出小部件1,341个初判错点中，XYZ正确标签排第2的有860点（64.13%），排第3的436点，排第4或更后45点。但GT平均概率只有16.52%，与第一名平均相差57.31个百分点；不能把高top-k覆盖解释为模型已经很接近正确判断。

两部件类别的top-2、三部件类别的top-3覆盖100%是标签空间决定的必然结果。上表单独标注这些情况，完整CSV另有逐类别、各分区和候选内外统计。它只能提示重新分类有潜力，不能证明一个轻量模型能学会正确排序。

## 7. 真实案例

案例来自原留出子集，全部使用固定末轮权重，前6例直接覆盖、后2例置信度筛选，事后选取只说明行为，不用于估计发生率。上排为完整GT/初判/A/B/C标签，下排突出目标部件真点、漏检与假阳性。某一例B好于A、C好于B不等于整个数据集上更好。

{chr(10).join(example_text)}

## 8. 这轮能说明什么，下一步怎么判断

- 如果末轮权重提出更多正确小部件答案，同时误改也增加，应把“建议能力提高”与“可用分割效果提高”分开。不能只挑GT理想选择或个别案例宣布有效。
- 后续开发可优先以B作为简单基线：新增约2.5万参数，当前测试加筛选后整体略高于C、小部件略低于C；C增至约5.4万参数，尚未显示一致优势。这是下一轮开发起点的建议，不把本轮测试表现倒用为已完成的正式模型选择。
- 首轮同时包含残差结构和偏重错点/小部件的训练权重。若整体退化，尚不能认定局部几何或部件查询本身无效；下一项有意义的单变量对照，是固定结构，比较普通交叉熵和当前加权交叉熵，检验过度修改是否主要来自训练目标。
- 若某个结构在固定提议下已有明显可利用空间，再研究接受策略；不能用旧法向量提议训练的接受器直接套到新提议上，并假定分数仍然有效。
- 本轮没有解决候选区外的高置信度错误，也没有获得语言语义知识。其结论受单种子、固定采样、冻结的128维特征和少样本类别限制。

## 复核与复现

`verification.json`从保存的逐点标签独立构建混淆矩阵，重算全部汇总、修正/误改、小部件恢复和假阳性；并检查候选区外不变、标签合法、预先锁定的权重哈希及开发集选择规则。原XYZ在368物体上的已知基线重现。

主要入口与文件：

- `protocol.json`、`diagnostic_addendum.json`、`locked_models.json`：原方案、透明补充诊断及测试前的权重锁定。
- `rank_summary.csv`：概率排名；`evaluation_summary.csv`：主结果与次要诊断总表。
- `evaluation_per_object.csv`、`evaluation_per_object_part.csv`、`evaluation_category_part.csv`：逐物体/逐部件/类别部件结果。
- `models/A|B|C/best.pth`：按预设条件选中的权重；`final_epoch.pth`：实际训练第24轮诊断权重；`training_curve.csv`：完整学习曲线。
- `traces/`：逐点初判、提议、候选位置及置信度；`feature_cache/`：可重建的大型冻结特征缓存，不应上传Git/LFS。

复现命令和环境见`README.md`。本轮没有自动提交或推送GitHub。
'''
    (HERE/'轻量纠错模型首轮实验报告.md').write_text(text,encoding='utf-8')
    (HERE/'README.md').write_text('''# 轻量纠错模型首轮实验（2026-11-18）

阅读[实验报告](轻量纠错模型首轮实验报告.md)。主结果与固定末轮诊断分开，避免把未通过条件的权重当成可用改进。

训练运行环境：`F:/envs/cv-lab/Scripts/python.exe`，PyTorch CUDA、NumPy；绘图与独立复核使用全局Python的NumPy、Matplotlib。固定RTX 4060、种子42。无需额外安装或付费服务。

顺序执行：

1. `python rank_diagnosis.py`
2. GPU Python：`python export_features.py --split val --limit 16`，`python verify_models.py`
3. GPU Python：`python export_features.py --split train`，`python export_features.py --split val`
4. GPU Python：`python train_refiners.py --variant all`
5. GPU Python：`python lock_diagnostic.py`，`python export_features.py --split test`
6. GPU Python：`python evaluate_locked.py`，`python diagnose_queries.py`
7. 全局Python：`python compare_previous_proposals.py`，`python summarize_categories.py`，`python verify_experiment.py`，`python make_report.py`

已有完整缓存和模型时不必重训。导出支持按完成批次续传，训练支持完成轮次后的恢复；复现诊断锁定应使用新实验目录，锁定脚本会拒绝在测试评测后改写。

大文件缓存仅供本机训练，不上传Git或Git LFS；小模型权重、脚本、报告可单独保存。CSV为UTF-8 BOM，比例以0到1表示。
''',encoding='utf-8')


def main():
    assert json.loads((HERE/'verification.json').read_text())['all_passed']
    summary,rank,parts=[read(p) for p in ['evaluation_summary.csv','rank_summary.csv','evaluation_per_object_part.csv']]
    baseline=json.loads((HERE/'development_baseline.json').read_text())
    plots(summary,rank,baseline);examples=cases(parts)+cases(parts,'confidence')
    (HERE/'selected_cases.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    report(summary,rank,baseline,examples)
    report_text=(HERE/'轻量纠错模型首轮实验报告.md').read_text(encoding='utf-8')
    import re
    references=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report_text)
    assert all((HERE/name).is_file() and (HERE/name).stat().st_size>1000 for name in references)
    (HERE/'artifact_checks.json').write_text(json.dumps(dict(all_passed=True,point_cloud_cases=len(examples),
        report_image_references=len(references),all_images_exist=True,case_image_counts_match_metric_rows=True),indent=2),encoding='utf-8')
    hashes={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
    (HERE/'script_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(json.dumps(dict(report=str(HERE/'轻量纠错模型首轮实验报告.md'),cases=len(examples)),ensure_ascii=False))


if __name__=='__main__':main()
