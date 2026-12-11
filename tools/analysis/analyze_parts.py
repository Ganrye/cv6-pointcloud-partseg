"""Paired object/part analysis; distinguish GT-present performance from absent parts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.analysis.analyze_results import write_table


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def key_rows(rows):
    keyed = {(r['object_id'], int(r['part'])): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError('Duplicate object/part records')
    return keyed


def mean(values):
    return float(np.mean(values)) if values else None


def summarize_parts(xyz, normals):
    a, b = key_rows(xyz), key_rows(normals)
    if not a or a.keys() != b.keys():
        raise ValueError('Object/part records do not match')
    groups, paired = {}, []
    for key, first in a.items():
        second = b[key]
        if first['category'] != second['category'] or int(first['gt_points']) != int(second['gt_points']):
            raise ValueError('Category or GT point counts differ')
        cat, part = first['category'], int(first['part'])
        groups.setdefault((cat, part), []).append((first, second))
        paired.append({'object_id':key[0], 'category':cat, 'part':part,
                       'gt_points':int(first['gt_points']),
                       'xyz_pred_points':int(first['pred_points']), 'normal_pred_points':int(second['pred_points']),
                       'xyz_intersection':int(first['intersection']), 'normal_intersection':int(second['intersection']),
                       'xyz_iou':float(first['iou']), 'normal_iou':float(second['iou']),
                       'delta_iou_pp':100*(float(second['iou'])-float(first['iou']))})
    table = []
    for (cat, part), pairs in sorted(groups.items()):
        present = [(x,y) for x,y in pairs if int(x['gt_points']) > 0]
        row = {'category':cat, 'part':part, 'objects':len(pairs), 'gt_present_objects':len(present),
               'gt_absent_objects':len(pairs)-len(present),
               'gt_points':sum(int(x['gt_points']) for x,_ in pairs)}
        for name, index in [('xyz',0), ('normal',1)]:
            all_rows = [pair[index] for pair in pairs]
            observed = [pair[index] for pair in present]
            inter = sum(int(x['intersection']) for x in all_rows)
            pred = sum(int(x['pred_points']) for x in all_rows)
            union = sum(int(x['union']) for x in all_rows)
            row.update({f'{name}_mean_iou_all':mean([float(x['iou']) for x in all_rows]),
                        f'{name}_mean_iou_present':mean([float(x['iou']) for x in observed]),
                        f'{name}_pooled_iou':inter/union if union else None,
                        f'{name}_point_recall':inter/row['gt_points'] if row['gt_points'] else None,
                        f'{name}_point_precision':inter/pred if pred else None,
                        f'{name}_completely_unpredicted':sum(int(x['pred_points'])==0 for x in observed),
                        f'{name}_zero_overlap_present':sum(int(x['intersection'])==0 for x in observed),
                        f'{name}_false_present':sum(int(x['gt_points'])==0 and int(x['pred_points'])>0 for x in all_rows)})
        row['delta_mean_iou_all_pp'] = 100*(row['normal_mean_iou_all']-row['xyz_mean_iou_all'])
        row['delta_mean_iou_present_pp'] = (100*(row['normal_mean_iou_present']-row['xyz_mean_iou_present'])
                                            if present else None)
        row['delta_pooled_iou_pp'] = (100*(row['normal_pooled_iou']-row['xyz_pooled_iou'])
                                      if row['normal_pooled_iou'] is not None and row['xyz_pooled_iou'] is not None else None)
        row['improved_present_objects'] = sum(float(y['iou'])-float(x['iou'])>1e-11 for x,y in present)
        row['degraded_present_objects'] = sum(float(y['iou'])-float(x['iou'])< -1e-11 for x,y in present)
        row['tied_present_objects'] = len(present)-row['improved_present_objects']-row['degraded_present_objects']
        table.append(row)
    return table, paired


def export_parts(results):
    results = Path(results)
    table, paired = summarize_parts(read_rows(results/'XYZ/analysis/per_shape_parts.csv'),
                                    read_rows(results/'XYZ_normals/analysis/per_shape_parts.csv'))
    write_table(results/'category_part_comparison.csv',table,list(table[0]))
    write_table(results/'paired_object_parts.csv',paired,list(paired[0]))
    category_rows=read_rows(results/'category_comparison.csv')
    checks=[]
    for category in category_rows:
        subset=[r for r in table if r['category']==category['category']]
        for name, key in [('xyz','xyz_iou'),('normal','normal_iou')]:
            value=float(np.mean([r[f'{name}_mean_iou_all'] for r in subset]))
            expected=float(category[key])
            if not np.isclose(value,expected,atol=1e-10,rtol=0):
                raise ValueError('Part-level all-object means do not reproduce category mIoU')
            checks.append({'category':category['category'],'model':name,'reconstructed':value,'recorded':expected})
    (results/'part_aggregation_check.json').write_text(json.dumps({'passed':True,'checks':checks},indent=2),encoding='utf-8')
    matrices = [np.load(results/group/'analysis/confusion_counts.npy',allow_pickle=False)
                for group in ('XYZ','XYZ_normals')]
    if any(m.shape != (50,50) for m in matrices) or not np.array_equal(matrices[0].sum(1),matrices[1].sum(1)):
        raise ValueError('Confusion matrices have different GT counts')
    confusion = []
    for row in table:
        cat, part = row['category'], row['part']
        for other in [r['part'] for r in table if r['category']==cat and r['part']!=part]:
            n, m = int(matrices[0][part,other]), int(matrices[1][part,other])
            confusion.append({'category':cat,'gt_part':part,'pred_part':other,
                              'xyz_points':n,'normal_points':m,'delta_points':m-n,
                              'xyz_fraction_of_gt':n/row['gt_points'] if row['gt_points'] else None,
                              'normal_fraction_of_gt':m/row['gt_points'] if row['gt_points'] else None})
    write_table(results/'part_confusion_comparison.csv',confusion,list(confusion[0]))
    fig, ax = plt.subplots(figsize=(10,14),constrained_layout=True)
    values = [r['delta_mean_iou_present_pp'] for r in table]
    ax.barh(range(len(table)),[v or 0 for v in values],color=['#16a34a' if v is not None and v>=0 else '#dc2626' for v in values])
    ax.set_yticks(range(len(table)),[f"{r['category']} / Part {r['part']} (GT n={r['gt_present_objects']})" for r in table],fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0,color='#475569',linewidth=.8)
    ax.set(xlabel='Normals - XYZ: mean part IoU on GT-present objects (pp)', title='Per-category, per-part effect of normals')
    fig.savefig(results/'figures/part_effect.png',dpi=150)
    plt.close(fig)
    fmt=lambda x:f'{100*x:.2f}%' if x is not None else 'n/a'
    lines=['# 物体与部件两级分析','',
           '共有 2874 个测试物体、16 个物体类别、50 个合法全局部件标签。每个物体采样 2048 点，两组在完全相同点上比较。',
           '', '## 指标口径','',
           '- 物体级：每物体在其全部合法部件上平均 IoU；类别级再平均物体。原始结果保留在 category_comparison.csv。',
           '- 部件级主诊断：只对 GT 中实际观测到该部件的物体，计算该部件 IoU 的平均。分母是 gt_present_objects，不是整类物体数。',
           '- 同时保留包含 GT 缺失物体的平均 IoU（双缺失记 1）、pooled IoU、点召回/精确率、完全未预测和缺失部件误预测次数。',
           '- 部件级诊断不是另一套官方 mIoU。按 GT 存在过滤后不能简单平均重建官方类别 mIoU；未观测值记空。',
           '- “完全未预测”是 GT 存在而预测点数为零；“零交集”还包含预测在错误位置的情况。',
           '- 部件名称未经确认，使用全局编号，不猜测语义。每组一个训练种子，差值是本轮观察，不代表稳定的因果收益。',
           '', '## 每类每部件对照（GT 存在的物体）','',
           '| 类别 | 部件 | 整类物体数 | GT存在物体数 | XYZ平均部件IoU | 法向量平均部件IoU | 差值/百分点 | 完全未预测 XYZ→法向量 | GT缺失误预测 XYZ→法向量 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        delta=f"{r['delta_mean_iou_present_pp']:+.2f}" if r['delta_mean_iou_present_pp'] is not None else 'n/a'
        lines.append(f"| {r['category']} | {r['part']} | {r['objects']} | {r['gt_present_objects']} | {fmt(r['xyz_mean_iou_present'])} | {fmt(r['normal_mean_iou_present'])} | {delta} | {r['xyz_completely_unpredicted']}→{r['normal_completely_unpredicted']} | {r['xyz_false_present']}→{r['normal_false_present']} |")
    lines += ['', '## 重点部件的不同指标', '']
    for cat, part in [('Lamp',26),('Motorbike',33),('Motorbike',34),('Table',49)]:
        matches=[r for r in table if r['category']==cat and r['part']==part]
        if not matches:
            continue
        r=matches[0]
        lines.append(f"- {cat} Part {part}：GT 存在物体数 {r['gt_present_objects']}，平均部件 IoU {fmt(r['xyz_mean_iou_present'])}→{fmt(r['normal_mean_iou_present'])}；完全未预测 {r['xyz_completely_unpredicted']}→{r['normal_completely_unpredicted']}，GT 缺失误预测 {r['xyz_false_present']}→{r['normal_false_present']}。")
    observed=[r for r in table if r['delta_mean_iou_present_pp'] is not None]
    up=sum(r['delta_mean_iou_present_pp']>1e-9 for r in observed)
    down=sum(r['delta_mean_iou_present_pp']< -1e-9 for r in observed)
    lines += [f'- 共 {len(observed)} 个 GT 有观测的部件中，平均部件 IoU 有 {up} 个上升、{down} 个下降。小样本类别的大差值需结合物体数量解读。',
              '- 平均 IoU 与完全遗漏次数可能向相反方向变化，不能用单一均值概括一个部件的表现。',
              '', 'part_aggregation_check.json 验证包含缺失约定的全部物体平均能重建每类官方 mIoU。',
              '', '![每类每部件差值](figures/part_effect.png)', '',
              '机器可读结果：category_part_comparison.csv（50 行）、paired_object_parts.csv（所有物体—合法部件对）、part_confusion_comparison.csv（同类部件间错分）。',
              '', '## 全量点云浏览', '',
              'tools/viewer/view_p3.py 可按类别、改善/退化及分数选择任意测试物体，同步旋转两组预测和 GT，逐部件高亮，并显示所选物体的部件 IoU。',
              '已有 48 张 PNG 是每类三种事后案例，浏览器访问的是完整 2874 个物体，不需要提前导出 2874 张 PNG。']
    (results/'物体与部件两级分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return table


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    rows=export_parts(args.results)
    print(f'Exported {len(rows)} category/part rows')
