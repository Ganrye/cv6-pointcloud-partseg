"""Readable report of matched CE/Dice training and independently verified diagnostics."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'normal_refiner_20261118'
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})

def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def val(r,k):return float(r[k])
def pct(r,k):return f'{val(r,k)*100:.2f}%'

def main():
    verified=json.loads((ROOT/'verification.json').read_text(encoding='utf-8'));assert verified['all_passed']
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    decision=json.loads((ROOT/'development_decision.json').read_text(encoding='utf-8'))
    lock=json.loads((ROOT/'locked_models.json').read_text(encoding='utf-8'))
    rows=read(ROOT/'evaluation_summary.csv');index={(r['split'],r['name']):r for r in rows}
    categories=read(ROOT/'evaluation_category.csv');parts=read(ROOT/'evaluation_per_object_part.csv')
    absorption={(r['split'],r['name']):r for r in read(ROOT/'small_part_absorption.csv')}
    bins=read(ROOT/'point_count_bins.csv');pre=json.loads((ROOT/'preflight.json').read_text(encoding='utf-8'))
    selected=decision['selected_coefficient'];coefficient=selected if selected is not None else .1
    dice_name=f'lambda_{coefficient:g}_seed_42';ce_name='lambda_0_seed_42'
    labels={'original':'法向量原模型','cache_initial':'缓存初始分类层',ce_name:'普通 CE 微调',
        'lambda_0.1_seed_42':'CE＋0.1 Dice','lambda_0.3_seed_42':'CE＋0.3 Dice'}
    order=['original','cache_initial',ce_name,'lambda_0.1_seed_42','lambda_0.3_seed_42']
    absent=[]
    for split,name in index:
        rs=[r for r in parts if r['split']==split and r['name']==name and int(r['gt'])==0]
        absent.append(dict(split=split,name=name,GT_absent_instances=len(rs),predicted_absent_instances=sum(int(r['predicted'])>0 for r in rs),
            predicted_absent_points=sum(int(r['predicted']) for r in rs),cleared_absent_instances=sum(int(r['first_predicted'])>0 and int(r['predicted'])==0 for r in rs)))
    with (ROOT/'absent_part_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(absent[0]));w.writeheader();w.writerows(absent)
    absent_index={(r['split'],r['name']):r for r in absent}
    metrics=['instance_miou','class_miou','small_mean_iou'];metric_names=['Instance mIoU','Class mIoU','小部件平均 IoU']
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    colors=['#94a3b8','#bac6cf','#4e879e','#70935d','#aa8156']
    for ax,k,name in zip(axes,metrics,metric_names):
        values=[val(index['test',n],k)*100 for n in order]
        ax.scatter(range(5),values,c=colors,s=65,zorder=3)
        ax.plot(range(5),values,color='#d4dce5',zorder=1)
        for j,y in enumerate(values):ax.annotate(f'{y:.2f}',(j,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(range(5),['原模型','缓存初始','CE','Dice 0.1','Dice 0.3'],rotation=22);ax.set_xlim(-.4,4.4)
        spread=max(values)-min(values);padding=max(.2,spread*.3);ax.set_ylim(min(values)-padding,max(values)+padding)
        ax.set_ylabel('%');ax.set_title(name);ax.grid(alpha=.2)
    fig.suptitle('种子 42：相同初始化、数据、24 轮预算，仅改变 Dice 系数')
    fig.savefig(ROOT/'01_首轮对照.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for coefficient0,color in [(0.,colors[2]),(.1,colors[3]),(.3,colors[4])]:
        curve=read(ROOT/f'models/lambda_{coefficient0:g}_seed_42/training_curve.csv')
        for ax,k in zip(axes,['ce','dice']):ax.plot([int(r['epoch']) for r in curve],[val(r,k) for r in curve],label=f'λ={coefficient0:g}',color=color)
    for ax,title in zip(axes,['训练集点级 CE','训练集按物体、部件平均的 Dice 损失']):ax.set_title(title);ax.set_xlabel('训练轮次');ax.grid(alpha=.2);ax.legend()
    fig.savefig(ROOT/'02_训练曲线.png',dpi=180);plt.close(fig)
    bin_order=['1-32','33-64','65-102','103-256','>256'];fig,ax=plt.subplots(figsize=(9,4.3),layout='constrained')
    for name,color in [('original',colors[0]),(ce_name,colors[2]),('lambda_0.1_seed_42',colors[3]),('lambda_0.3_seed_42',colors[4])]:
        data={r['point_bin']:r for r in bins if r['split']=='test' and r['name']==name}
        ax.plot(range(5),[val(data[b],'mean_iou')*100 for b in bin_order],'o-',color=color,label=labels[name])
    ax.set_xticks(range(5),bin_order);ax.set_xlabel('物体内该 GT 部件的采样点数');ax.set_ylabel('GT 存在部件平均 IoU（%）');ax.set_title('按部件点数分组；只统计 GT 存在部件');ax.grid(alpha=.2);ax.legend()
    fig.savefig(ROOT/'03_点数分组.png',dpi=180);plt.close(fig)
    case_parts=[r for r in parts if r['split']=='test' and r['name']==dice_name]
    ce_parts={(r['object_id'],int(r['part'])):r for r in parts if r['split']=='test' and r['name']==ce_name}
    objects=json.loads((SOURCE/'feature_cache/test/manifest.json').read_text(encoding='utf-8'))['objects'];positions={r['object_id']:i for i,r in enumerate(objects)}
    points=np.load(SOURCE/'feature_cache/test/points.npy',mmap_mode='r');gt=np.load(SOURCE/'feature_cache/test/truth.npy',mmap_mode='r');allowed=np.load(SOURCE/'feature_cache/test/allowed.npy',mmap_mode='r')
    predictions={}
    for name in ['original',ce_name,dice_name]:
        with np.load(ROOT/'predictions'/f'test_{name}.npz') as a:predictions[name]=a['labels']
    eligible=[]
    for r in case_parts:
        i=positions[r['object_id']];point=points[i];az,el=np.deg2rad(25),np.deg2rad(12)
        u=point[:,0]*np.cos(az)+point[:,2]*np.sin(az);v=point[:,1]*np.cos(el)+(-point[:,0]*np.sin(az)+point[:,2]*np.cos(az))*np.sin(el)
        aspect=np.ptp(u)/max(np.ptp(v),1e-9)
        if .25<=aspect<=4:eligible.append(r)
    cases=[];used=set()
    for role in ['gain','harm','absent']:
        pool=[r for r in eligible if r['object_id'] not in used]
        if role in ['gain','harm']:
            pool=[r for r in pool if 10<=int(r['gt'])<=102]
            if not pool:continue
            key=lambda r:val(r,'iou')-val(ce_parts[r['object_id'],int(r['part'])],'iou')
            r=(max if role=='gain' else min)(pool,key=key)
            if (role=='gain' and key(r)<=0) or (role=='harm' and key(r)>=0):continue
            reason='小部件 IoU 改善例' if role=='gain' else '小部件 IoU 退化例'
        else:
            pool=[r for r in pool if int(r['gt'])==0 and int(r['fp'])>int(ce_parts[r['object_id'],int(r['part'])]['fp'])]
            if not pool:continue
            r=max(pool,key=lambda r:int(r['fp'])-int(ce_parts[r['object_id'],int(r['part'])]['fp']));reason='GT 缺失部件误报增加例'
        used.add(r['object_id']);i=positions[r['object_id']];part=int(r['part']);point=points[i];az,el=np.deg2rad(25),np.deg2rad(12)
        u=point[:,0]*np.cos(az)+point[:,2]*np.sin(az);v=point[:,1]*np.cos(el)+(-point[:,0]*np.sin(az)+point[:,2]*np.cos(az))*np.sin(el)
        palette=dict(zip(allowed[i][allowed[i]>=0],['#2563eb','#f07d16','#16a563','#a855f7','#d82d51','#7891a9']))
        fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained');target=gt[i]==part;stats=[]
        for j,(name,pred) in enumerate([('GT',gt[i])]+[(n,predictions[n][i]) for n in ['original',ce_name,dice_name]]):
            axes[0,j].scatter(u,v,c=[palette[p] for p in pred],s=5,linewidths=0,alpha=.85);axes[0,j].set_title('GT' if name=='GT' else labels[name])
            ax=axes[1,j];ax.scatter(u,v,c='#d5dfe9',s=4,alpha=.5,linewidths=0)
            if name=='GT':ax.scatter(u[target],v[target],c='#ce5869',s=15,linewidths=0);ax.set_title(f'Part{part} GT\n{target.sum()} 点')
            else:
                tp=target&(pred==part);fn=target&(pred!=part);fp=~target&(pred==part)
                for mask,color in [(fn,'#e18a2f'),(fp,'#a445bd'),(tp,'#17977c')]:ax.scatter(u[mask],v[mask],c=color,s=14,linewidths=0)
                ax.set_title(f'正确 {tp.sum()}\n假阳性 {fp.sum()}',fontsize=10);stats.append(dict(name=name,tp=int(tp.sum()),fp=int(fp.sum())))
            axes[0,j].axis('off');ax.axis('off');axes[0,j].set_aspect('equal');ax.set_aspect('equal')
        handles=[Line2D([0],[0],marker='o',linestyle='',color=c,label=l) for c,l in [('#ce5869','GT 目标部件'),('#17977c','正确真点'),('#e18a2f','漏掉真点'),('#a445bd','误收其他点')]]
        fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False);fig.suptitle(f'{r["category"]} Part{part}｜{reason}｜λ={coefficient:g}')
        (ROOT/'cases').mkdir(exist_ok=True);file=f'cases/{len(cases)+1:02d}_{r["category"]}_Part{part}.png';fig.savefig(ROOT/file,dpi=155);plt.close(fig)
        assert stats[-1]['tp']==int(r['tp']) and stats[-1]['fp']==int(r['fp'])
        cr=ce_parts[r['object_id'],part];assert stats[-2]['tp']==int(cr['tp']) and stats[-2]['fp']==int(cr['fp'])
        cases.append(dict(object_id=r['object_id'],category=r['category'],part=part,GT=int(target.sum()),reason=reason,file=file,
            coefficient=coefficient,posthoc_selection=True,stats=stats,ce_iou=val(cr,'iou'),dice_iou=val(r,'iou'),
            delta_tp=int(r['tp'])-int(cr['tp']),delta_fp=int(r['fp'])-int(cr['fp'])))
    (ROOT/'selected_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    ce=index['test',ce_name];dice=index['test',dice_name]
    lines=['# 部件均衡监督：冻结骨干、仅微调最后分类层','',
        '## 实验结论与范围','',
        '本轮观察到 Dice 对小部件有小幅附加收益，但相对原模型的较大一部分提升已经由普通 CE 微调得到。应把“继续微调的收益”与“改变监督形式的收益”分开。','',
        ('开发集达到预先规定的复现条件，选择 λ='+str(selected)+'，并对普通 CE 与该配置补充种子 7、123。' if selected is not None else '开发集没有任何 Dice 系数达到预先规定的复现条件，因此按计划停止追加种子。下文完整保留 λ=0.1、0.3 的首轮结果，不根据测试集重新选择。'),'',
        '本实验只更新法向量模型最后的 128→50 分类层，共 6,450 个参数；前面的特征提取、输入变换、归一化统计保持冻结。覆盖全部 2,048 个采样点，使用类别合法标签做推理；没有接入 B 版纠错头。','',
        '## 种子 42 的完整对照','',
        table(['方法']+metric_names,[[labels[n]]+[pct(index['test',n],k) for k in metrics] for n in order]),'',
        '原模型是历史完整精度骨干预测；缓存初始分类层是从相同权重、半精度特征重建的未微调结果。CE 与两种 Dice 训练都使用同一份缓存和相同初始化，损失之外的条件一致。只有开发集选定的配置才用于正式后续复现，未选配置的测试结果仅作完整诊断。','',
        '![首轮结果](01_首轮对照.png)','',
        '## 开发集决定','',
        table(['系数']+metric_names+['小部件精确率'],[[r['coefficient']]+[f'{r[k]*100:.2f}%' for k in metrics]+[f'{r["small_precision"]*100:.2f}%'] for r in decision['development']]),'',
        '复现条件在训练前固定：相对普通 CE，小部件平均 IoU 至少提高 1.0 个百分点；Instance mIoU 下降不超过 0.2 个百分点，Class mIoU 下降不超过 0.5 个百分点，小部件精确率下降不超过 2.0 个百分点。符合条件时按小部件 IoU、整体 IoU、较小系数依次选择。','']
    if selected is not None:
        lines += ['## 三个配对种子的结果','',table(['种子','CE 整体','Dice 整体','CE 小部件','Dice 小部件','小部件变化'],[[s,pct(index['test',f'lambda_0_seed_{s}'],'instance_miou'),pct(index['test',f'lambda_{selected:g}_seed_{s}'],'instance_miou'),pct(index['test',f'lambda_0_seed_{s}'],'small_mean_iou'),pct(index['test',f'lambda_{selected:g}_seed_{s}'],'small_mean_iou'),f'{(val(index["test",f"lambda_{selected:g}_seed_{s}"],"small_mean_iou")-val(index["test",f"lambda_0_seed_{s}"],"small_mean_iou"))*100:+.2f}'] for s in [42,7,123]]),'']
        aggregate=[]
        for c in [0.,selected]:
            for k in metrics:
                values=np.array([val(index['test',f'lambda_{c:g}_seed_{s}'],k)*100 for s in [42,7,123]])
                aggregate.append(dict(coefficient=c,metric=k,mean_percent=float(values.mean()),sample_std_pp=float(values.std(ddof=1))))
        with (ROOT/'paired_seed_aggregate.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
        lines += [table(['系数','指标','均值 ± 样本标准差'],[[r['coefficient'],r['metric'],f'{r["mean_percent"]:.2f} ± {r["sample_std_pp"]:.2f}%'] for r in aggregate]),'',
            '所有种子都从同一预训练权重开始，本轮随机性主要来自小批量顺序；不包含骨干重新初始化或重新采样数据的波动。','']
    lines += ['## 训练曲线与损失定义','',
        '原损失保留未加权的 50 类逐点交叉熵；Dice 使用已知类别合法标签内归一化的概率。对每个物体的每个 GT 存在部件，D=(2Σpg+ε)/(Σp+Σg+ε)，ε=1e-6；先平均各部件的 1−D，再平均物体。GT 缺失部件不进入 Dice 平均，但仍受原 CE 约束。总损失为 CE＋λDice。','',
        '原模型特征变换正则项在骨干及采样均冻结后不依赖最后分类层，因此本次省略该常数；两组处理相同，不改变分类层梯度。没有沿用 B 版的错点或小部件点权重。','',
        '![训练曲线](02_训练曲线.png)','',
        '## 小部件恢复、误报与吸收','',
        '本节完整列出两个系数；下方案例和逐类别表使用固定 '+f'λ={coefficient:g} 的种子 42；'+('这是开发集选定配置。' if selected is not None else '这是预设 λ=0.1 的诊断展示，不表示该系数被开发集选中。'),'',
        table(['方法','小部件 IoU','召回率','精确率','小部件误报点','新增 GT 缺失标签'],[[labels[n]]+[pct(index['test',n],k) for k in ['small_mean_iou','small_recall','small_precision']]+[index['test',n]['small_fp'],index['test',n]['new_absent_part_activations']] for n in ['original',ce_name,'lambda_0.1_seed_42','lambda_0.3_seed_42']]),'',
        table(['方法','GT 缺失却被预测的部件实例','这些标签的预测点数'],[[labels[n],absent_index['test',n]['predicted_absent_instances'],absent_index['test',n]['predicted_absent_points']] for n in ['original',ce_name,'lambda_0.1_seed_42','lambda_0.3_seed_42']]),'',
        table(['方法','小部件 GT 点全错的实例','完全没预测出该标签的实例','小部件错点','错到更大部件','错到最大部件'],[[labels[n]]+[absorption['test',n][k] for k in ['small_no_correct_GT_point','small_no_predicted_label','small_wrong_points','wrong_to_larger','wrong_to_largest']] for n in ['original',ce_name,'lambda_0.1_seed_42','lambda_0.3_seed_42']]),'',
        '小部件定义为物体内 GT 点数 1–102（≤5%）。更大/最大部件按同一物体 GT 点数判断，仅用于离线统计。“GT 点全错”不等于预测中完全没有该标签，因为该标签也可能出现在错误位置。吸收同时看绝对错点和去向，剩余错点的比例不能单独代表改进。','',
        '![点数分组](03_点数分组.png)','',
        '## 16 类对照','',
        table(['类别','物体数','原模型','普通 CE',f'Dice {coefficient:g}','Dice−CE（百分点）'],[[cat,next(r['objects'] for r in categories if r['split']=='test' and r['category']==cat and r['name']=='original')]+[pct(next(r for r in categories if r['split']=='test' and r['category']==cat and r['name']==n),'instance_miou') for n in ['original',ce_name,dice_name]]+[f'{(val(next(r for r in categories if r["split"]=="test" and r["category"]==cat and r["name"]==dice_name),"instance_miou")-val(next(r for r in categories if r["split"]=="test" and r["category"]==cat and r["name"]==ce_name),"instance_miou"))*100:+.2f}'] for cat in sorted({r['category'] for r in categories})]),'',
        '## 具体点云案例','',
        '案例在评测后按部件 IoU 改善/退化及误报增量选取，并限制投影宽高比保证可见；不能代表出现频率。GT、原模型、普通微调和 Dice 微调使用同一采样点与视角。','']
    for c in cases:lines += [f'### {c["category"]} Part{c["part"]}：{c["reason"]}','',f'物体：`{c["object_id"]}`，GT {c["GT"]} 点。相对普通 CE，部件 IoU 从 {c["ce_iou"]*100:.2f}% 变为 {c["dice_iou"]*100:.2f}%，正确点变化 {c["delta_tp"]:+d}，误报点变化 {c["delta_fp"]:+d}。','',f'![{c["reason"]}]({c["file"]})','']
    lines += ['## 旧 audit 子集','',
        table(['方法']+metric_names,[[labels[n]]+[pct(index['audit',n],k) for k in metrics] for n in order]),'',
        '旧 audit 只有 368 个物体，部分小类别只有 1 个物体，且已在以前分析中查看。本表用于完整披露，不用于系数选择，也不能当作全新独立验证。','',
        '## 核验、设置与边界','',
        f'- 缓存重建在验证集 {pre["validation_points"]} 点中有 {pre["validation_reconstruction_changed_points"]} 点标签与原模型不同（{pre["validation_reconstruction_changed_fraction"]*100:.5f}%）；最高合法概率差 {pre["max_legal_probability_difference"]:.6f}。原模型与缓存初始结果均单列，训练对照共享缓存。',
        '- 12,105 训练物体，1,499 开发物体，368 旧 audit，2,874 测试物体；固定 SHA256+MT19937 种子42采样，每物体2,048点。训练集只使用一份固定采样，没有增强或重采样。',
        '- AdamW，初始学习率1e-4，权重衰减1e-4，余弦至1e-5，批量32，24轮，梯度裁剪5，FP32，无混合精度；所有组均固定末轮。',
        '- Dice 已与独立 NumPy 公式核对，梯度有限且小批量损失下降；GT 不作为模型前向输入。源骨干和全部分类层权重校验通过。',
        f'- 使用独立混淆矩阵复算 {verified["object_rows_checked"]} 条逐物体记录、{verified["part_rows_checked"]} 条逐物体部件记录及类别汇总，原法向量基线复现一致。详见 verification.json。',
        '- λ 只依据开发集选择，配对复现是否启动也由开发集决定；之后锁定全部权重再查看新模型 audit/test 结果。旧测试集已用于此前分析，不能称为全新盲测。',
        '- 这项结果只检验冻结特征上的最后分类层监督，不能替代端到端训练的均衡监督实验，也不能据此否定所有 Dice 或部件均衡方法。未自动替换现有模型。','',
        '- GT 缺失只表示当前采样和标注中没有该标签，不能据此断定物理结构不存在或标注有误。新增激活是相对原模型新增的缺失标签预测，另表也保留全部缺失标签误预测的绝对数量。','',
        '## 文件','',
        'protocol.json 为训练前固定设置；development_decision.json 保存开发集决定；locked_models.json 保存测试前权重哈希；evaluation_summary.csv、evaluation_category.csv、evaluation_per_object.csv、evaluation_per_object_part.csv 保存完整指标；small_part_absorption.csv 和 point_count_bins.csv 保存错误去向与点数分组。模型末轮权重可单独使用，恢复训练优化器状态和逐点预测只留本机。','']
    (ROOT/'部件均衡监督实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (ROOT/'artifact_checks.json').write_text(json.dumps(dict(all_passed=True,case_count=len(cases),case_TP_FP_checked=True,
        metric_rows_independently_verified=True,coefficient_selected_on_development=selected),indent=2),encoding='utf-8')
    print('balanced supervision report and figures saved')

if __name__=='__main__':main()
