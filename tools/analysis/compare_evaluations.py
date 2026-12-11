"""Compare two complete P3 prediction exports with exact point/GT alignment checks."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from tools.analysis.analyze_results import write_table, part_size_diagnostics
from partseg.experiment_utils import point_palette


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def indexed(rows):
    result = {row['object_id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate object IDs')
    return result


def point_changes(truth, first, second):
    if truth.shape != first.shape or truth.shape != second.shape:
        raise ValueError('Point label shapes differ')
    a, b = first == truth, second == truth
    return {'wrong_to_right': int((~a & b).sum()), 'right_to_wrong': int((a & ~b).sum()),
            'both_right': int((a & b).sum()), 'both_wrong': int((~a & ~b).sum())}


def load_arrays(directory, entry):
    root = (directory / 'all_predictions').resolve()
    path = (root / entry['file']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Prediction file is outside export directory')
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in ('points', 'truth', 'prediction')}


def compare_reference(directory, reference):
    if reference is None:
        return None
    recorded = json.loads((reference / 'metrics.json').read_text(encoding='utf-8-sig'))
    actual = json.loads((directory / 'metrics.json').read_text(encoding='utf-8-sig'))
    for key in ('checkpoint_sha256', 'eval_sampling', 'objects', 'points'):
        if recorded[key] != actual[key]:
            raise ValueError(f'Reference protocol differs: {key}')
    old, new = indexed(read_csv(reference / 'per_shape.csv')), indexed(read_csv(directory / 'per_shape.csv'))
    if old.keys() != new.keys():
        raise ValueError('Reference object IDs differ')
    return {'reference_run_id': recorded.get('run_id'),
            'metric_delta': {k: actual[k] - recorded[k] for k in ('accuracy', 'class_miou', 'instance_miou')},
            'max_abs_shape_iou_delta': max(abs(float(new[k]['iou']) - float(old[k]['iou'])) for k in old),
            'max_abs_shape_accuracy_delta': max(abs(float(new[k]['accuracy']) - float(old[k]['accuracy'])) for k in old)}


def case_figure(path, category, identity, role, parts, a, b, row):
    xyz, gt = a['points'], a['truth']
    palette = point_palette(parts)
    colors = [[palette[int(x)] for x in labels] for labels in (gt, a['prediction'], b['prediction'])]
    colors += [np.where(gt == labels, '#cbd5e1', '#ef4444').tolist() for labels in (a['prediction'], b['prediction'])]
    center = (xyz.min(0) + xyz.max(0)) / 2
    radius = max(float(np.ptp(xyz, axis=0).max())/2, .01)*1.08
    fig = plt.figure(figsize=(16, 4.5), constrained_layout=True)
    for i, (title, color) in enumerate(zip(('Ground truth', 'XYZ', 'XYZ + normals', 'XYZ errors', 'Normals errors'), colors), 1):
        ax = fig.add_subplot(1, 5, i, projection='3d')
        ax.scatter(*xyz.T, c=color, s=3, depthshade=False, rasterized=True)
        ax.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
               zlim=(center[2]-radius, center[2]+radius), title=title)
        ax.set_box_aspect((1,1,1))
        ax.view_init(elev=20, azim=-60, vertical_axis='y')
        ax.set_axis_off()
    fig.suptitle(f"{category} | {role} | {identity}\nShape IoU {row['xyz_iou']:.3f} -> {row['normal_iou']:.3f}; "
                 f"delta {row['delta_iou_pp']:+.2f} pp; wrong->right {row['wrong_to_right']}; right->wrong {row['right_to_wrong']}")
    fig.legend(handles=[Line2D([], [], color=color, marker='o', linestyle='', label=f'Part {part}')
                        for part, color in palette.items()], loc='lower center', ncol=len(parts), frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare(xyz, normals, output, reference_xyz=None, reference_normals=None, make_figures=True):
    xyz, normals, output = map(Path, (xyz, normals, output))
    configs = [json.loads((p/'config.json').read_text(encoding='utf-8-sig')) for p in (xyz, normals)]
    metrics = [json.loads((p/'metrics.json').read_text(encoding='utf-8-sig')) for p in (xyz, normals)]
    if metrics[0]['eval_sampling'] != metrics[1]['eval_sampling']:
        raise ValueError('Sampling protocols differ')
    if configs[0]['args']['num_votes'] != configs[1]['args']['num_votes']:
        raise ValueError('Vote counts differ')
    manifests = [indexed(read_csv(p/'all_predictions/manifest.csv')) for p in (xyz, normals)]
    shapes = [indexed(read_csv(p/'per_shape.csv')) for p in (xyz, normals)]
    if not manifests[0] or any(m.keys() != manifests[0].keys() for m in manifests + shapes):
        raise ValueError('Missing predictions or differing object IDs')
    parts = {}
    for row in read_csv(xyz/'analysis/per_shape_parts.csv'):
        parts.setdefault(row['category'], set()).add(int(row['part']))
    references = {'XYZ': compare_reference(xyz, reference_xyz), 'XYZ_normals': compare_reference(normals, reference_normals)}
    paired = []
    for identity, entry in manifests[0].items():
        other = manifests[1][identity]
        if entry['category'] != other['category']:
            raise ValueError('Object categories differ')
        a, b = load_arrays(xyz, entry), load_arrays(normals, other)
        if not np.array_equal(a['points'], b['points']) or not np.array_equal(a['truth'], b['truth']):
            raise ValueError(f'{identity}: points or GT are not exactly aligned')
        n = len(a['truth'])
        if a['points'].shape != (n,3) or not n:
            raise ValueError('Invalid cloud shape')
        for arrays, records in zip((a,b), shapes):
            rec = records[identity]
            if int(rec['points']) != n or rec['category'] != entry['category']:
                raise ValueError('Per-object metadata differs from prediction export')
            if not np.isin(arrays['prediction'], list(parts[entry['category']])).all():
                raise ValueError('Prediction contains illegal part')
            accuracy = float((arrays['prediction'] == arrays['truth']).mean())
            ious = []
            for part in sorted(parts[entry['category']]):
                gt, pred = arrays['truth'] == part, arrays['prediction'] == part
                union = (gt | pred).sum()
                ious.append(float((gt & pred).sum()/union) if union else 1.)
            if not np.isclose(accuracy, float(rec['accuracy']), atol=1e-9, rtol=0) or not np.isclose(np.mean(ious), float(rec['iou']), atol=1e-9, rtol=0):
                raise ValueError('Predictions do not reproduce per-object metrics')
        first, second = shapes[0][identity], shapes[1][identity]
        paired.append({'object_id': identity, 'category': entry['category'], 'points': n,
                       'xyz_iou': float(first['iou']), 'normal_iou': float(second['iou']),
                       'delta_iou_pp': 100*(float(second['iou'])-float(first['iou'])),
                       'xyz_accuracy': float(first['accuracy']), 'normal_accuracy': float(second['accuracy']),
                       **point_changes(a['truth'], a['prediction'], b['prediction'])})
    totals = {key: sum(r[key] for r in paired) for key in ('points','wrong_to_right','right_to_wrong','both_right','both_wrong')}
    if totals['points'] != sum(totals[k] for k in ('wrong_to_right','right_to_wrong','both_right','both_wrong')):
        raise ValueError('Point transitions do not add up')
    net = totals['wrong_to_right']-totals['right_to_wrong']
    expected = (metrics[1]['accuracy']-metrics[0]['accuracy'])*totals['points']
    if not np.isclose(net, expected, atol=1e-6, rtol=0):
        raise ValueError('Net point correction does not match accuracy delta')
    output.mkdir(parents=True, exist_ok=True)
    write_table(output/'paired_objects.csv', sorted(paired,key=lambda r:(r['delta_iou_pp'],r['object_id'])), list(paired[0]))
    categories, selections = [], []
    for cat in sorted(parts):
        rows = sorted((r for r in paired if r['category']==cat), key=lambda r:(r['xyz_iou'],r['object_id']))
        if not rows:
            continue
        delta = sorted(rows, key=lambda r:(r['delta_iou_pp'],r['object_id']))
        categories.append({'category': cat, 'objects': len(rows), 'xyz_iou': float(np.mean([r['xyz_iou'] for r in rows])),
                           'normal_iou': float(np.mean([r['normal_iou'] for r in rows])),
                           'delta_iou_pp': float(np.mean([r['delta_iou_pp'] for r in rows])),
                           'improved': sum(r['delta_iou_pp']>1e-9 for r in rows),
                           'degraded': sum(r['delta_iou_pp']< -1e-9 for r in rows),
                           'tied': sum(abs(r['delta_iou_pp'])<=1e-9 for r in rows),
                           **{key: sum(r[key] for r in rows) for key in ('wrong_to_right','right_to_wrong','both_wrong')}})
        for role, row in [('xyz_median',rows[(len(rows)-1)//2]),('largest_gain',delta[-1]),('largest_drop',delta[0])]:
            selections.append({'role':role, **row})
    write_table(output/'category_comparison.csv', categories, list(categories[0]))
    write_table(output/'selected_cases.csv', selections, ['role',*paired[0]])
    sizes=[]
    for group, directory in [('XYZ',xyz),('XYZ_normals',normals)]:
        sizes.extend({'model':group, **r} for r in part_size_diagnostics(read_csv(directory/'analysis/per_shape_parts.csv')))
    write_table(output/'part_size_comparison.csv', sizes, list(sizes[0]))
    summary = {'objects': len(paired), **totals, 'net_corrected_points': net,
               'improved_objects': sum(r['delta_iou_pp']>1e-9 for r in paired),
               'degraded_objects': sum(r['delta_iou_pp']< -1e-9 for r in paired),
               'tied_objects': sum(abs(r['delta_iou_pp'])<=1e-9 for r in paired),
               'exact_points_and_gt_alignment': True, 'reference_checks': references,
               'evaluations': {key:{'directory':str(p.resolve()),'run_id':m['run_id'],
                                   'checkpoint_sha256':m['checkpoint_sha256'], 'eval_sampling':m['eval_sampling'],
                                   'class_miou':m['class_miou'],'instance_miou':m['instance_miou'], 'accuracy':m['accuracy']}
                              for key,p,m in zip(('XYZ','XYZ_normals'),(xyz,normals),metrics)}}
    (output/'comparison.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    if make_figures:
        figures = output/'figures'
        figures.mkdir(exist_ok=True)
        fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
        axes[0].scatter([r['xyz_iou'] for r in paired],[r['normal_iou'] for r in paired],s=5,alpha=.35)
        axes[0].plot([0,1],[0,1],color='grey',linewidth=1)
        axes[0].set(xlabel='XYZ shape IoU',ylabel='Normals shape IoU',xlim=(0,1),ylim=(0,1))
        axes[1].hist([r['delta_iou_pp'] for r in paired],bins=60,color='#2563eb')
        axes[1].axvline(0,color='grey',linewidth=1)
        axes[1].set(xlabel='Shape IoU delta (percentage points)',ylabel='Objects')
        fig.savefig(figures/'paired_distribution.png',dpi=150)
        plt.close(fig)
        for selection in selections:
            identity=selection['object_id']
            case_figure(figures/f"{selection['category']}_{selection['role']}.png", selection['category'], identity,
                        selection['role'],sorted(parts[selection['category']]),load_arrays(xyz,manifests[0][identity]),
                        load_arrays(normals,manifests[1][identity]),selection)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz',type=Path,required=True)
    parser.add_argument('--normals',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference_xyz',type=Path)
    parser.add_argument('--reference_normals',type=Path)
    parser.add_argument('--no_figures',action='store_true')
    args=parser.parse_args()
    summary=compare(args.xyz,args.normals,args.output,args.reference_xyz,args.reference_normals,not args.no_figures)
    print(json.dumps({k:v for k,v in summary.items() if k!='evaluations'},indent=2))


if __name__=='__main__':
    main()
