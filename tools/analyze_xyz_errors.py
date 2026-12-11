"""Rank XYZ part errors and audit actual training coverage without inference."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.analysis.analyze_results import write_table
from data_utils.ShapeNetDataLoader import PartNormalDataset


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def analyze(results,data):
    results=Path(results)
    dataset=PartNormalDataset(root=data,split='train')
    recorded=json.loads((results/'XYZ/provenance.json').read_text(encoding='utf-8'))
    if dataset.split_summary['membership_sha256'] != recorded['data']['membership_sha256']:
        raise ValueError('Training split fingerprints differ from XYZ evaluation provenance')
    category_counts=Counter(cat for cat,_ in dataset.datapath)
    part_objects=Counter()
    train_points=Counter()
    for i,(cat,path) in enumerate(dataset.datapath):
        raw=np.loadtxt(path,dtype=np.float32,usecols=(-1,))
        if not np.isfinite(raw).all() or not np.equal(raw,np.floor(raw)).all():
            raise ValueError(f'Non-integer training labels: {path}')
        labels=raw.astype(np.int32)
        if not np.isin(labels,dataset.seg_classes[cat]).all():
            raise ValueError(f'Illegal training labels: {path}')
        ids,counts=np.unique(labels,return_counts=True)
        for part,count in zip(ids,counts):
            part_objects[int(part)]+=1
            train_points[int(part)]+=int(count)
        if (i+1)%2000==0:
            print(f'Audited {i+1}/{len(dataset)} training objects',flush=True)
    matrix=np.load(results/'XYZ/analysis/confusion_counts.npy',allow_pickle=False)
    by_part=defaultdict(list)
    for row in read_csv(results/'XYZ/analysis/per_shape_parts.csv'):
        if int(row['gt_points'])>0:
            by_part[int(row['part'])].append(row)
    table=[]
    for row in read_csv(results/'category_part_comparison.csv'):
        part=int(row['part']); cat=row['category']
        gt=int(matrix[part].sum()); correct=int(matrix[part,part]); wrong=gt-correct
        offdiag=matrix[part].copy();offdiag[part]=0
        top=int(offdiag.argmax()) if wrong else None
        values=by_part[part]
        table.append({'category':cat,'part':part,'gt_test_points':gt,'wrong_test_points':wrong,
                      'point_error_rate':wrong/gt if gt else None,
                      'mean_object_part_iou':float(row['xyz_mean_iou_present']) if values else None,
                      'test_objects_with_part':len(values),'completely_unpredicted':int(row['xyz_completely_unpredicted']),
                      'median_sampled_gt_points':float(np.median([int(r['gt_points']) for r in values])) if values else None,
                      'train_category_objects':category_counts[cat], 'train_objects_with_part':part_objects[part],
                      'train_raw_part_points':train_points[part],
                      'top_wrong_prediction_part':top,'top_confusion_points':int(offdiag[top]) if top is not None else 0,
                      'top_confusion_fraction_of_errors':int(offdiag[top])/wrong if wrong else None})
    table.sort(key=lambda r:-(r['point_error_rate'] if r['point_error_rate'] is not None else -1))
    write_table(results/'xyz_part_error_ranking.csv',table,list(table[0]))
    provenance={'train_objects':len(dataset),'split_summary':dataset.split_summary,
                'training_counts':'full raw train objects/labels before epoch sampling; not unique exposure per epoch',
                'test_error_rate':'sum wrong GT points / sum GT points for that part, with replacement sampled points',
                'mean_part_iou':'unweighted mean on GT-present test objects; distinct from point error rate'}
    (results/'xyz_training_coverage.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    chosen=table[:10]
    for row in table:
        if row['category']=='Table' and row['part']==49 and row not in chosen:
            chosen.append(row)
    lines=['# XYZ 基线：高错分率部件与训练覆盖','',
           '只分析 XYZ 模型，未混入法向量预测。测试集 2874 个物体，每物体 2048 个采样点。', '',
           '**点错分率 = 该 GT 部件中预测错误的采样点总数 / 该 GT 部件采样点总数**，即 1−部件点召回率。它与 1−IoU 不同，也不惩罚其他部件误分进来的点。部件 IoU 在 GT 存在物体上等权平均。', '',
           '| 类别 / 部件 | 点错分率 | 平均部件IoU | 完全未预测/GT存在测试物体 | 每物体该部件点数中位数 | 类别训练物体数 | 含该部件训练物体数 | 最常错分到 / 占错点比例 |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in chosen:
        lines.append(f"| {r['category']} / {r['part']} | {100*r['point_error_rate']:.2f}% | {100*r['mean_object_part_iou']:.2f}% | {r['completely_unpredicted']}/{r['test_objects_with_part']} | {r['median_sampled_gt_points']:g} | {r['train_category_objects']} | {r['train_objects_with_part']} | Part {r['top_wrong_prediction_part']} / {100*r['top_confusion_fraction_of_errors']:.1f}% |")
    lines += ['', '前十行按点错分率降序。Table Part 49 是额外补充的低 IoU、高遗漏案例，不属于前十名；防止汇总点数掩盖小部件实例的完全遗漏。', '',
              '## 三个原因假设如何验证','',
              '1. **训练数据少**：这里统计了有效 train 划分的类别物体数与真正含该标签的物体数。数量少是可核查事实，但不能单独证明导致错误。应同时比较同类其他部件及训练量充足的难部件。',
              '2. **同类形态差异大**：本表尚未量化形态多样性。后续对同一难部件选取多个高分/低分物体，检查结构、位置和部件组合是否变化；需要 train 与 test 的形态覆盖对照，不能由低分直接推断。',
              '3. **部件相似难区分**：表中列出最常错分去向及其占全部错点的比例，先检查是否集中、是否双向混淆，再看几何图。混淆集中并不自动证明外形相似，也可能来自部件尺寸、空间邻接或标签语义不一致。',
              '4. **补充因素：部件点数与采样**：点数中位数很小、整部件遗漏多时，应检查小部件监督与采样保留。训练覆盖按原始完整点文件统计，测试存在性按采样后 GT 统计，两者口径不同，不能直接相除当作频率变化。', '',
              '不使用测试 GT 决定训练采样或调参。全 50 部件数据见 xyz_part_error_ranking.csv；训练划分与口径见 xyz_training_coverage.json。']
    (results/'XYZ高错分部件分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(chosen,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/p3_20261029')
    parser.add_argument('--data',type=Path,default=ROOT/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
    args=parser.parse_args()
    analyze(args.results,args.data)
