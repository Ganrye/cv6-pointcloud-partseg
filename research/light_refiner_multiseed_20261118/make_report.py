"""Summarize every seed, sample standard deviation, class variability and fixed-policy costs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})

def read(name):
    with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    assert json.loads((ROOT/'verification.json').read_text(encoding='utf-8'))['all_passed']
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'));seeds=p['seeds']
    rows=read('evaluation_summary.csv');cats=read('evaluation_category.csv')
    index={(r['split'],int(r['seed']),r['policy']):r for r in rows}
    metric=['instance_miou','class_miou','small_mean_iou']
    names=['Instance mIoU','Class mIoU','小部件平均 IoU']
    aggregate=[]
    for split in ['development','audit','test']:
        for policy in ['raw','confidence']:
            for k in metric:
                x=np.array([float(index[split,s,policy][k])*100 for s in seeds])
                base=float(index[split,-1,'keep'][k])*100
                aggregate.append(dict(split=split,policy=policy,metric=k,seeds=len(seeds),baseline_percent=base,
                    mean_percent=x.mean(),sample_std_pp=x.std(ddof=1),min_percent=x.min(),max_percent=x.max(),
                    mean_gain_pp=x.mean()-base,positive_seeds=int((x>base).sum()),
                    new_four_mean_percent=x[1:].mean(),new_four_std_pp=x[1:].std(ddof=1)))
    with (ROOT/'aggregate.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    aindex={(r['split'],r['policy'],r['metric']):r for r in aggregate}
    base=index['test',-1,'keep'];conf=[index['test',s,'confidence'] for s in seeds]
    sections=['# B 版轻量纠错：多随机种子复现（2026-11-18）','',
        '## 结果','',
        '固定 XYZ 骨干与采样点，B 版纠错头共比较 5 个训练种子：42、7、123、2026、3407。42 复用首轮权重，另外 4 个新训练；每次固定 24 轮，保留所有结果，不挑种子或轮次。下表为 2,874 个测试物体，均值 ± 样本标准差，单位为百分比；提升单位为百分点。','',
        '| 方法 | Instance mIoU | Class mIoU | 小部件平均 IoU |','|---|---:|---:|---:|',
        '| XYZ | '+' | '.join(f'{float(base[k])*100:.2f}%' for k in metric)+' |']
    for policy,label in [('raw','B 直接覆盖'),('confidence','B 固定置信度筛选')]:
        sections.append('| '+label+' | '+' | '.join(f'{aindex["test",policy,k]["mean_percent"]:.2f} ± {aindex["test",policy,k]["sample_std_pp"]:.2f}' for k in metric)+' |')
    gains=[aindex['test','confidence',k] for k in metric]
    sections += ['',f'固定置信度筛选后，Instance 平均提升 **{gains[0]["mean_gain_pp"]:+.2f}** 个百分点，小部件平均 IoU 提升 **{gains[2]["mean_gain_pp"]:+.2f}** 个百分点；对应指标分别有 **{gains[0]["positive_seeds"]}/5**、**{gains[2]["positive_seeds"]}/5** 个种子优于 XYZ。',
        '',f'只统计本轮 4 个新种子，Instance 为 {gains[0]["new_four_mean_percent"]:.2f} ± {gains[0]["new_four_std_pp"]:.2f}%，小部件为 {gains[2]["new_four_mean_percent"]:.2f} ± {gains[2]["new_four_std_pp"]:.2f}%。',
        '', '![各个种子](01_各随机种子结果.png)','',
        '## 每个种子的原始结果','',
        '| 种子 | 直接覆盖 Instance | 筛选后 Instance | 筛选后 Class | 筛选后小部件 IoU | 筛选后修正点 | 筛选后误改点 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in seeds:
        r=index['test',s,'confidence'];raw=index['test',s,'raw']
        sections.append(f'| {s}{"（首轮复用）" if s==42 else ""} | {float(raw["instance_miou"])*100:.3f}% | '+
            ' | '.join(f'{float(r[k])*100:.3f}%' for k in metric)+f' | {r["wrong_to_right"]} | {r["right_to_wrong"]} |')
    sections += ['', '筛选规则固定为：新答案在该物体合法标签内的最高概率不低于原答案，才接受修改。仅处理原先 XYZ 置信度最低的 409/2,048 个点；不是根据两份答案是否一致来选点。不同模型的置信度未必天然可比，该规则的作用由这里的同条件对照衡量。','',
        '## 小部件恢复与代价','',
        '小部件定义为：该物体的 GT 中有 1–102 个采样点（占比不超过 5%）。平均 IoU 只平均 GT 中实际存在的小部件，不等于整个数据集的部件宏平均。','',
        '| 种子 | 小部件修正点 | 小部件误改点 | 新增小标签误报 | 清除小标签误报 | 完全漏检中恢复至少一点 | 完全漏检中恢复至少一半 | 新激活 GT 缺失标签 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in conf:
        sections.append('| '+str(r['seed'])+' | '+' | '.join(str(r[k]) for k in ['small_wrong_to_right','small_right_to_wrong','small_added_fp','small_removed_fp','wholly_missed_small_any_recovered','wholly_missed_small_half_recovered','new_absent_part_activations'])+' |')
    sections += ['',f'测试集共有 {base["small_instances"]} 个小部件实例、{base["small_gt_points"]} 个小部件 GT 点；其中 XYZ 对 {base["initial_wholly_missed_small"]} 个实例没有预测对任何一个 GT 点。上述恢复分母固定，GT 缺失标签的激活也统计在全部合法部件上。','',
        '## 类别层面的稳定性','',
        '| 类别 | 测试物体数 | XYZ | B 筛选后均值 ± 标准差 | 平均变化 | 提升种子数 |',
        '|---|---:|---:|---:|---:|---:|']
    catindex={(r['split'],int(r['seed']),r['policy'],r['category']):r for r in cats}
    catnames=sorted({r['category'] for r in cats});deltas=[]
    for cat in catnames:
        baseline=catindex['test',-1,'keep',cat];b=float(baseline['instance_miou'])*100
        x=np.array([float(catindex['test',s,'confidence',cat]['instance_miou'])*100 for s in seeds])
        deltas.append(x-b)
        sections.append(f'| {cat} | {baseline["objects"]} | {b:.2f}% | {x.mean():.2f} ± {x.std(ddof=1):.2f}% | {x.mean()-b:+.2f} | {int((x>b).sum())}/5 |')
    sections += ['', '![类别变化](02_类别变化.png)','',
        '## 开发集与旧 audit','',
        '| 数据 | 方法 | Instance mIoU | Class mIoU | 小部件 IoU |',
        '|---|---|---:|---:|---:|']
    for split in ['development','audit']:
        b=index[split,-1,'keep']
        sections.append('| '+split+' | XYZ | '+' | '.join(f'{float(b[k])*100:.2f}%' for k in metric)+' |')
        sections.append('| '+split+' | B 筛选后 | '+' | '.join(f'{aindex[split,"confidence",k]["mean_percent"]:.2f} ± {aindex[split,"confidence",k]["sample_std_pp"]:.2f}' for k in metric)+' |')
    sections += ['', '旧 audit 只有 368 个物体，其中 Bag、Cap、Earphone、Rocket 各仅 1 个物体。整体与小部件均值不能掩盖这些类别的波动；类别均值会对少量点导致的缺失标签激活很敏感。audit 已反复查看，不能当作新独立测试集。','',
        '## 实验范围与核验','',
        '- 所有种子使用同一个冻结 PointNet XYZ 骨干，B 版 25,490 个可训练参数；12105 个训练物体、1499 个开发物体、368 个旧 audit 物体、2874 个测试物体。训练数据划分互斥。',
        '- 保持首轮的损失、优化器、学习率计划、32 近邻、候选点规则、24 轮末轮权重和置信度筛选不变，仅改变初始化与训练物体排列。为了节省计算，不逐轮评测开发集；末轮固定，因此不影响权重选择。',
        '- 所有新种子先完成训练并锁定权重哈希，再开始本轮开发/audit/test 结果汇总。首轮测试结果已看过，本轮是针对已提出方案的稳定性复查，不是新的盲测。',
        '- 标准差使用 ddof=1，衡量固定数据与骨干下的训练随机性；不包含骨干重训、重新抽样、数据集变化或系统误差。不能把 5 次运行视为 5 个独立数据集。',
        '- 这轮复现的是首轮固定置信度筛选的正向次要配置。首轮直接覆盖未通过开发集保留条件的记录仍成立，本轮没有改写那条结论，也未自动替换已有模型。',
        '- 独立混淆矩阵重新计算汇总、逐物体和 16 类结果；检查权重哈希、候选点规则、合法标签、候选区外不修改，以及种子 42 与首轮 audit/test 结果完全一致。详见 verification.json。','',
        '![新种子的训练曲线](03_训练曲线.png)','',
        '## 文件与复现','',
        '`protocol.json` 固定实验范围；`locked_models.json` 保存全部权重哈希；`models/seed_*/final_epoch.pth` 保存新权重；`evaluation_summary.csv` 和 `aggregate.csv` 保存原始指标及汇总；`evaluation_category.csv`、`evaluation_per_object.csv` 保存类别与逐物体结果；`predictions/` 保存本机逐候选点答案及概率，供独立复核，不上传 Git。','',
        '依次运行 `run_study.py`（有 CUDA 的 PyTorch 环境）、`verify_results.py`、`make_report.py`（NumPy、Matplotlib）。需要相邻的首轮实验代码和完整本机特征缓存；可用环境变量 REFINER_SOURCE 指向其他完整首轮目录。','']
    (ROOT/'多随机种子复现报告.md').write_text('\n'.join(sections),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    for ax,k,name in zip(axes,metric,names):
        y=np.array([float(index['test',s,'confidence'][k])*100 for s in seeds])
        raw=np.array([float(index['test',s,'raw'][k])*100 for s in seeds])
        ax.plot(range(5),raw,'o--',color='#b68d40',label='直接覆盖')
        ax.plot(range(5),y,'o-',color='#167e87',label='置信度筛选')
        ax.axhline(float(base[k])*100,color='#586275',ls=':',label='XYZ')
        ax.set_xticks(range(5),[str(s) for s in seeds]);ax.set_xlabel('训练种子（42 为首轮复用）');ax.set_title(name);ax.set_ylabel('%');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.suptitle('B 版：固定 24 轮与固定筛选规则，报告全部 5 个种子');fig.tight_layout();fig.savefig(ROOT/'01_各随机种子结果.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,7))
    delta=np.array(deltas);limit=max(abs(delta.min()),abs(delta.max()))
    im=ax.imshow(delta,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    for i in range(len(catnames)):
        for j in range(5):ax.text(j,i,f'{delta[i,j]:+.1f}',ha='center',va='center',fontsize=9,color='white' if abs(delta[i,j])>limit*.6 else '#152238')
    ax.set_xticks(range(5),seeds);ax.set_yticks(range(len(catnames)),catnames);ax.set_xlabel('训练种子');ax.set_title('B 置信度筛选：相对 XYZ 的类别 mIoU 变化');fig.colorbar(im,ax=ax,label='百分点');fig.tight_layout();fig.savefig(ROOT/'02_类别变化.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for s in p['new_seeds']:
        curve=read(f'models/seed_{s}/training_curve.csv');ax.plot([int(r['epoch']) for r in curve],[float(r['train_weighted_ce']) for r in curve],label=f'seed {s}')
    ax.set_xlabel('训练轮次');ax.set_ylabel('加权交叉熵');ax.set_title('B 版 4 个新种子的训练曲线');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(ROOT/'03_训练曲线.png',dpi=180);plt.close(fig)
    print('report and 3 figures saved')

if __name__=='__main__':main()
