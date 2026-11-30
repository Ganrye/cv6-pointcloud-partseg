"""Reproduce a bounded audit from surviving historical aggregates, without weights."""
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path('F:/cv lab')
OUT = Path(__file__).resolve().parent

def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def one(pattern, text, cast=int):
    found = re.search(pattern, text)
    if not found: raise ValueError('Missing required log field: ' + pattern)
    return cast(found.group(1))

def parse_changes(text):
    summary, categories, pairs = [], [], []
    for match in re.finditer(r'======== (\w+) ========\s*(.*?)(?=\n======== |\Z)', text, re.S):
        tag, body = match.groups()
        total=one(r'points=(\d+)',body); wrong=one(r'points=\d+\s+wrong=(\d+)',body)
        selected=one(r'selected=(\d+)',body); changed=one(r'changed=(\d+)',body)
        selected_wrong=one(r'wrong recalled by selected top10%:\s*(\d+)/',body)
        fixed=one(r'wrong->right:\s*(\d+)',body)
        harmed=one(r'right->wrong:\s*(\d+)',body)
        wrong_changed=one(r'wrong->wrong \(label changed\):\s*(\d+)',body)
        assert changed == fixed + harmed + wrong_changed
        assert one(r'net fix \(w2r - r2w\):\s*(-?\d+)',body)==fixed-harmed
        right=selected-selected_wrong
        row=dict(run=tag,split='historical_test',evaluation='forced_overwrite_top10',
                 all_points=total,first_wrong=wrong,selected=selected,selected_wrong=selected_wrong,
                 selected_correct=right,changed=changed,wrong_to_right=fixed,right_to_wrong=harmed,
                 wrong_to_wrong_changed=wrong_changed,wrong_to_wrong_all=selected_wrong-fixed,
                 right_to_right=right-harmed,net_fixed=fixed-harmed,
                 selected_error_pct=100*selected_wrong/selected,
                 error_coverage_pct=100*selected_wrong/wrong,
                 selected_wrong_repaired_pct=100*fixed/selected_wrong,
                 selected_correct_harmed_pct=100*harmed/right,
                 beneficial_share_of_changes_pct=100*fixed/changed,
                 harm_cancels_fix_pct=100*harmed/fixed,
                 net_point_accuracy_pp=100*(fixed-harmed)/total,
                 gt_oracle_gate_point_accuracy_upper_bound_pp=100*fixed/total,
                 actual_gate_metrics_available=False)
        assert row['wrong_to_wrong_all']+row['right_to_right']+fixed+harmed==selected
        summary.append(row)
        catblock=body.split('--- per category (selected) ---',1)[1].split('--- top change pairs',1)[0]
        cats=[]
        for m in re.finditer(r'^(\w+)\s+([\d.]+)%\s+([\d.]+)%\s+(\d+)\s+(\d+)\s+(-?\d+)\s*$',catblock,re.M):
            cat, er, cp, a, b, net=m.groups();a,b,net=map(int,(a,b,net));assert a-b==net
            cats.append(dict(run=tag,category=cat,selected_error_pct_rounded=float(er),
                             changed_pct_rounded=float(cp),wrong_to_right=a,right_to_wrong=b,net_fixed=net))
        assert len(cats)==16
        assert sum(q['wrong_to_right'] for q in cats)==fixed
        assert sum(q['right_to_wrong'] for q in cats)==harmed
        categories.extend(cats)
        for m in re.finditer(r'^\s+(\d+)\s*->\s*(\d+):\s*(\d+)\s*$',body.split('--- top change pairs',1)[1],re.M):
            a,b,n=map(int,m.groups())
            pairs.append(dict(run=tag,old_pred=a,new_pred=b,changed_points=n,gt_available=False,
                              interpretation='prediction transition only; cannot assign correction or harm'))
    assert {q['run'] for q in summary}=={'old_top_s_refine','union_wrong_s_refine'}
    return summary,categories,pairs

def parse_selection(text):
    total=one(r'points=(\d+)',text);wrong=one(r'points=\d+ wrong=(\d+)',text)
    rows=[]
    for m in re.finditer(r'top(\d+)%:.*?selected_wrong=(\d+) / selected=(\d+)',text):
        top,err,sel=map(int,m.groups())
        rows.append(dict(source='s_bands_outside_topk.out',split='historical_test',top_pct=top,
                         total_points=total,total_wrong=wrong,selected_points=sel,
                         selected_wrong=err,selected_correct=sel-err,
                         error_recall_pct=100*err/wrong,selected_error_pct=100*err/sel,
                         selected_correct_pct=100*(sel-err)/sel))
    assert len(rows)==3
    # This log uses ceil(2048*ratio); refine log uses floor. Preserve separate denominators.
    assert rows[0]['selected_points']==589170
    assert rows[0]['selected_points']!=586296
    return rows

def locate(relative, needle):
    lines=(ROOT/relative).read_text(encoding='utf-8-sig').splitlines()
    found=[i+1 for i,line in enumerate(lines) if needle in line]
    if not found:raise ValueError(f'Cannot locate audit evidence: {relative}: {needle}')
    return found[0]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary,categories,pairs=parse_changes((ROOT/'viz_msg_baseline/analyze_refine_changes.out').read_text(encoding='utf-8-sig'))
    selection=parse_selection((ROOT/'viz_msg_baseline/s_bands_outside_topk.out').read_text(encoding='utf-8-sig'))
    write_csv('历史二判_修改去向.csv',summary)
    write_csv('历史二判_16类收益.csv',categories)
    write_csv('历史二判_预测标签转移.csv',pairs)
    write_csv('历史选点_覆盖与误选.csv',selection)
    checks=[
        ('gate_target','xhb/train_partseg_unc.py','target = wrong_mask.float()',
         'confirmed_in_current_source','门控目标是初判错误，不等于本次修改有收益；不代表旧无门控运行使用此目标'),
        ('gate_weight','xhb/train_partseg_unc.py','loss_gate = refine_gate_bce(',
         'confirmed_in_current_source','门控也使用错误/正确加权；需结合实际checkpoint配置，不能把默认值视为历史运行参数'),
        ('soft_train_hard_eval','xhb/train_partseg_unc.py','mix_logp = soft_mix_logprob(',
         'confirmed_in_current_source','软混合训练，硬接受评测；差异是候选机制，不是已验证原因'),
        ('unmasked_training_error','xhb/train_partseg_unc.py','pred = seg_pred.argmax(dim=-1)',
         'confirmed_in_current_source','训练错误标签来自全部50类argmax，历史评测用物体类别允许部件；实际差异需逐点检查'),
        ('unmasked_apply','xhb/refine_head.py','conf_f = first_cen.exp().max(dim=-1).values',
         'confirmed_in_current_source','门控置信度和是否改变基于全50类，可能与受限部件预测的实际标签变化不同'),
        ('accepted_not_changed','xhb/eval_refine_test.py','n_changed += int(ch.sum())',
         'confirmed_in_current_source','该脚本把apply_mask计作label changed；应另存accepted与final!=first，不能据此修正旧日志数字'),
        ('historical_api_mismatch','xhb/analyze_refine_changes.py','refine_logits = refine_head(',
         'confirmed_in_current_source','旧分析脚本期望单输出，当前二判头返回(refined,gate)，不能用当前源码直接解释旧权重行为'),
    ]
    audit=[dict(issue=k,file=f,line=locate(f,n),status=status,finding=desc) for k,f,n,status,desc in checks]
    write_csv('二判代码_核查记录.csv',audit)
    availability=[
        dict(item='旧test两组强制覆盖修改去向',status='recovered',reason='幸存日志有全局及16类计数'),
        dict(item='旧验证集门控前与门控后逐点预测',status='unavailable',reason='权重和逐点导出缺失，用户确认无备份'),
        dict(item='旧小部件收益表',status='unavailable',reason='无逐物体GT部件点数、初判与提议的对齐记录；分类别计数不能替代'),
        dict(item='旧门控接受与拒绝混淆矩阵',status='unavailable',reason='现存改点日志是强制覆盖版，无门控分数或接受掩码'),
        dict(item='旧边界修补与整块遗漏失败图',status='unavailable',reason='没有对齐的旧GT/初判/提议；现有P3图来自不同模型'),
        dict(item='当前PointNet P3数据',status='separate_evidence',reason='可用于独立研究，不冒充旧PointNet++重跑结果'),
    ]
    write_csv('诊断材料_可用性.csv',availability)
    inputs=['STATUS.md','xhb/train_partseg_unc.py','xhb/refine_head.py','xhb/analyze_refine_changes.py',
            'xhb/eval_refine_test.py','xhb/patch_refine.py','viz_msg_baseline/analyze_refine_changes.out',
            'viz_msg_baseline/s_bands_outside_topk.out','viz_msg_baseline/test_first_vs_refine.tsv',
            'viz_msg_baseline/uncertainty_quality_msg_unc_bce.tsv','viz_msg_baseline/lambda_sweep.tsv']
    manifest={f:dict(sha256=hashlib.sha256((ROOT/f).read_bytes()).hexdigest(),bytes=(ROOT/f).stat().st_size) for f in inputs}
    (OUT/'来源与核验.json').write_text(json.dumps(dict(date='2026-11-16',scope='surviving historical test aggregates and present source; no new inference',
        inputs=manifest,checks=['global transition partition','changed = w2r + r2w + changed w2w','16 category sums match global',
        'separate selection log denominators','all source anchors located'],runs=summary),ensure_ascii=False,indent=2),encoding='utf-8')
    old,union=summary
    catmap={q['category']:q for q in categories if q['run']==old['run']}
    catlines='\n'.join(f"| {cat} | {q['wrong_to_right']:,} | {q['right_to_wrong']:,} | {q['net_fixed']:+,} |" for cat,q in sorted(catmap.items()))
    code_lines='\n'.join(f"- **{q['issue']}**：[{q['file']} 第{q['line']}行](../../{q['file']}#L{q['line']})。{q['finding']}。" for q in audit)
    report=f'''# 旧PointNet++二判复盘：改对收益为什么被抵消

日期：2026-11-16。依据现存日志和代码完成，不是新验证集评测。用户确认旧权重无备份，本轮不重训。

## 主要判断

已有证据支持把研究重点从“进一步富集错点”转为“修改是否产生净收益”。旧强制覆盖版确实提出了正确修正，但大量原本正确点被改坏。当前门控代码的监督目标仍是“初判是否错误”，与“候选答案是否优于初判”不同，这是值得优先研究的目标错位。它尚不能被认定为旧实验失败的已证实原因。

上一轮讨论有一处需要纠正：`analyze_refine_changes.out` 的两组记录是旧强制覆盖版；当前`refine_head.py`是后来的残差门控版，接口也不同。不能把旧改点计数当成门控效果，也不能说已经证明门控拒绝了多少正确建议。

## 1. 选点有效，但候选点仍以正确点为主

独立的`s_bands_outside_topk.out`使用5,885,952个test点，初判错329,151个。Top10%选中589,170点，其中错167,858点，错误率28.49%，仍有421,312个正确点。Top20%的候选错误率降至20.15%。

不要混合分母：该选点日志每物体选205点（向上取整），下面改点日志每物体选204点（向下取整），且初判总错数不同。两份结果分别保留，不能视为完全相同的一次采样。

## 2. 修改去向：正确建议存在，误改抵消明显

| 指标 | old_top_s_refine | union_wrong_s_refine |
|---|---:|---:|
| 全部点数 | {old['all_points']:,} | {union['all_points']:,} |
| 初判总错点 | {old['first_wrong']:,} | {union['first_wrong']:,} |
| 选中点数 | {old['selected']:,} | {union['selected']:,} |
| 选中点中初判错 | {old['selected_wrong']:,} | {union['selected_wrong']:,} |
| 修改标签点数 | {old['changed']:,} | {union['changed']:,} |
| 错改对 | {old['wrong_to_right']:,} | {union['wrong_to_right']:,} |
| 对改错 | {old['right_to_wrong']:,} | {union['right_to_wrong']:,} |
| 错改另一错误标签 | {old['wrong_to_wrong_changed']:,} | {union['wrong_to_wrong_changed']:,} |
| 净修正 | {old['net_fixed']:+,} | {union['net_fixed']:+,} |
| 选中错点被修正比例 | {old['selected_wrong_repaired_pct']:.2f}% | {union['selected_wrong_repaired_pct']:.2f}% |
| 选中正确点被改坏比例 | {old['selected_correct_harmed_pct']:.2f}% | {union['selected_correct_harmed_pct']:.2f}% |
| 错改对收益被对改错抵消 | {old['harm_cancels_fix_pct']:.2f}% | {union['harm_cancels_fix_pct']:.2f}% |
| 对全体点准确率的净变化 | {old['net_point_accuracy_pp']:+.4f}个百分点 | {union['net_point_accuracy_pp']:+.4f}个百分点 |

旧版的{old['wrong_to_right']:,}个正确建议，不能证明二判足够强，但可以排除“二判从来没提供有效信息”。另一方面，它仅修正选中错点的{old['selected_wrong_repaired_pct']:.2f}%，所以不能只归责于修改选择。

Union版修改更多，但两组初判错点数不同、训练方式也不同。因此只能说该运行净恶化，不能以两列差异证明“扩大候选集合造成恶化”；两组评测选点比例其实同为Top10%。

### 仅作离线诊断的GT理想选择上界

若保留原有提议，只接受GT确认的错改对，旧版点准确率最多增加{old['gt_oracle_gate_point_accuracy_upper_bound_pp']:.4f}个百分点；Union版为{union['gt_oracle_gate_point_accuracy_upper_bound_pp']:.4f}个百分点。这里用GT决定接受，只表示这批固定提议中可被利用的正确修正量，不是可部署方法，也不是模型能力的普遍上界。

不能将净点数直接换算成mIoU提升。`test_first_vs_refine.tsv`另外保留Instance mIoU 85.308%到85.522%、Class mIoU 82.491%到82.554%的历史结果；缺少运行清单和逐点对齐信息，本报告不将它与上述某次日志强行绑定。

## 3. 分类别收益可恢复，小部件收益不能恢复

以下是旧强制覆盖版的全类别修改计数，不是逐部件结果。

| 类别 | 错改对 | 对改错 | 净修正 |
|---|---:|---:|---:|
{catlines}

其余运行见`历史二判_16类收益.csv`。类别净增点数不能代替类别mIoU，也不能证明该类小部件获益。修改转移如49变47只能说明预测标签变化：没有对应GT，不知道是修正还是吞掉真实49点，更没有同物体部件规模，不能据此计算小部件吸收。

## 4. 当前源码核查：可确认的设计与待验证机制

{code_lines}

### 门控的监督目标与修改价值不同

对一个点，初判错了，二判仍可能给出另一个错误答案。当前`refine_gate_bce`会将这种点标为正例，因为它只接收`wrong_mask`，并未检查候选预测是否正确。修正研究目标应比较候选与原答案：

| 初判 | 候选 | 点准确率意义下修改收益 | 诊断含义 |
|---|---|---:|---|
| 错 | 对 | +1 | 有益提议 |
| 对 | 错 | -1 | 有害提议 |
| 错 | 错 | 0 | 不是成功纠错；不同错误标签仍可能改变部件IoU |
| 对 | 对 | 0 | 正确标签未变，不需要修改 |

上表用于训练监督或离线诊断，GT不能参与推理。下一次研究应冻结提议器，再验证接受器能否区分有益、有害、无收益提议，不把“原来有错”直接当“应该接受此次修改”。

默认错误权重4、正确权重1会改变门控分数含义。在理想加权BCE条件下，若特征条件错误概率为p，最优输出是4p/(4p+1-p)，0.5阈值对应p=0.2，而非p=0.5。这只是默认参数下的数学解释，不是旧权重实测，也未计入置信度等额外接受条件。不能简单据此指定新阈值。

## 5. 这一轮做不到什么

旧服务器已销毁，用户确认无备份。本机检索到的官方MSG权重不含本次自训的不确定性/二判头；当前P3权重又属于另一组PointNet实验。它们都不能替代丢失权重。

- 无法重跑旧验证集，无法分离门控前提议与门控后结果。
- 无法还原旧部件点数、逐物体小部件IoU与完全遗漏率。
- 无法从聚合表恢复具体失败点云或判断边界/整块遗漏。当前P3图片不能冒充旧失败图。
- 未实施新训练、门控调参、候选区扩大或PPT修改。

具体材料状态见`诊断材料_可用性.csv`。不生成填零的小部件收益表或虚构失败图。

## 6. 明确的下一实验选择

**优先研究“判断这次修改是否更好”的接受目标，而不是再扩大高不确定性候选区，也不是直接加深二判头。** 这是源码与旧误修改统计共同提出的候选方向，尚无有效性结论。

若后续恢复研究，应以现存PointNet权重建立独立、可保存的验证集配对实验，固定初判、候选点和候选答案，再单独比较接受规则。先以少量物体验证记录链路，不为复原旧PointNet++而重新训练三个阶段。新的实验名称、模型与采样单独记录，不能称为旧运行复现。

最小对照为保留初判、全部采用固定提议、现有接受规则、新接受目标，GT理想选择仅作离线上界。阈值只在验证集选。只有当有益提议本身足够且接受选择仍有缺口时，才投入接受器训练；若固定提议很少正确，则改为补充几何/上下文，而不是继续调门控。

验收同时看错改对、对改错、小部件IoU/召回/误收/完全遗漏、主体IoU及运行成本。逐物体检查边界修补与整块遗漏，先人工标注清楚案例，不假设自动分型已经完成。

## 复现与来源

运行`python reproduce.py`可从原始幸存文件重新生成六张CSV、来源哈希及本报告。计数分区和16类加总均执行断言。未将人工四舍五入比例当作精确计数。来源路径与SHA256见`来源与核验.json`。
'''
    report+='''

## 图表与源码反例

![修改收益与误改](历史二判_修正与误改.png)

![16类净修正](历史二判_16类净收益.png)

`verify_audit.py`使用幸存代码和人工构造的微型输入，确认两种行为：初判错、候选仍错时，错误目标仍鼓励高门控；以及全50类argmax改变但允许部件内标签未变时，apply可以为真。它们是源码行为反例，不是旧权重实测，不用于估算发生率。损坏一个历史计数时，汇总核验会拒绝继续。

逐点工具`trace_tools.py`已补齐：可保存同一物体的原始推理输出，并分别统计提议收益、门控接受/拒绝、实际改标签和逐部件指标。`verify_trace_tools.py`用临时合成夹具检查四种提议状态、无效接受、小部件计数及非法合并拒绝，夹具不写入研究结果。由于旧权重没有备份，这套工具没有对旧模型做新推理。接入说明见`逐点诊断接入说明.md`。
'''
    (OUT/'旧二判诊断报告.md').write_text(report,encoding='utf-8')
    print(json.dumps({'runs':len(summary),'category_rows':len(categories),'prediction_pairs':len(pairs),
        'code_checks':len(audit),'report':str(OUT/'旧二判诊断报告.md'),'new_inference':False,'all_assertions_passed':True},ensure_ascii=False))

if __name__=='__main__':main()
