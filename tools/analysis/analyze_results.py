"""P3 analysis exports; rebuild tables from an evaluation folder without a GPU."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def write_table(path, rows, fields):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def part_size_diagnostics(part_rows):
    """Sizes count sampled points (including replacement duplicates), not physical area."""
    result = []
    for name, low, high in [('1-32',1,32),('33-128',33,128),('129-512',129,512),('513+',513,float('inf'))]:
        rows = [r for r in part_rows if low <= int(r['gt_points']) <= high]
        gt = sum(int(r['gt_points']) for r in rows)
        inter = sum(int(r['intersection']) for r in rows)
        result.append({'sampled_gt_size':name,'part_instances':len(rows),
                       'completely_missed':sum(int(r['pred_points']) == 0 for r in rows),
                       'gt_points':gt,'correct_points':inter,'point_recall':inter/gt if gt else None,
                       'mean_part_iou':float(np.mean([float(r['iou']) for r in rows])) if rows else None})
    return result


def export_analysis(directory, summary, categories, shapes, analysis=None):
    directory = Path(directory)
    out = directory / 'analysis'
    out.mkdir(exist_ok=True)
    ids = [row['object_id'] for row in shapes]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate object IDs in evaluation')
    if not shapes:
        raise ValueError('No per-object results')
    grouped = {cat: [row for row in shapes if row['category'] == cat] for cat in categories}
    if sum(map(len, grouped.values())) != len(shapes):
        raise ValueError('Unknown object category')
    checks = {'objects': len(shapes), 'points': sum(int(row['points']) for row in shapes),
              'instance_miou': float(np.mean([float(row['iou']) for row in shapes])),
              'class_miou': float(np.mean([np.mean([float(r['iou']) for r in rows])
                                          for rows in grouped.values() if rows])),
              'accuracy': sum(float(r['accuracy']) * int(r['points']) for r in shapes) /
                          sum(int(r['points']) for r in shapes)}
    for key, value in checks.items():
        if not np.isclose(value, summary[key], rtol=0, atol=1e-9):
            raise ValueError(f'Per-object aggregation differs for {key}: {value} != {summary[key]}')
    table, ranked, selections = [], [], []
    for cat, rows in sorted(grouped.items()):
        if len(rows) != categories[cat]['count']:
            raise ValueError(f'Category count differs: {cat}')
        if rows and not np.isclose(np.mean([float(r['iou']) for r in rows]), categories[cat]['iou'], atol=1e-9, rtol=0):
            raise ValueError(f'Category IoU differs: {cat}')
        values = np.array([float(row['iou']) for row in rows])
        table.append({'category': cat, 'objects': len(rows),
                      'mean_iou': float(values.mean()) if rows else None,
                      'median_iou': float(np.median(values)) if rows else None,
                      'p10_iou': float(np.quantile(values, .1)) if rows else None,
                      'min_iou': float(values.min()) if rows else None,
                      'point_error_ge_20pct': sum(float(r['accuracy']) <= .8 for r in rows)})
        ordered = sorted(rows, key=lambda r: (float(r['iou']), r['object_id']))
        ranked.extend({'rank_in_category': i + 1, **r} for i, r in enumerate(ordered))
        if ordered:
            for role, index in [('worst', 0), ('median', (len(ordered)-1)//2)]:
                selections.append({'selection': role, **ordered[index]})
    write_table(out / 'category_summary.csv', table,
                ['category', 'objects', 'mean_iou', 'median_iou', 'p10_iou', 'min_iou', 'point_error_ge_20pct'])
    fields = ['object_id', 'category', 'points', 'accuracy', 'iou']
    write_table(out / 'ranked_shapes.csv', ranked, ['rank_in_category', *fields])
    write_table(out / 'selected_shapes.csv', selections, ['selection', *fields])
    (out / 'aggregation_check.json').write_text(json.dumps({'passed': True, **checks}, indent=2), encoding='utf-8')
    lines = ['# P3 evaluation analysis', '',
             'All scores are 0–1. Rows describe this checkpoint, not repeated-training significance.', '',
             '| Category | Objects | Mean IoU | Median IoU | P10 IoU |',
             '|---|---:|---:|---:|---:|']
    for row in table:
        fmt = lambda v: f'{v:.4f}' if v is not None else 'n/a'
        lines.append(f"| {row['category']} | {row['objects']} | {fmt(row['mean_iou'])} | {fmt(row['median_iou'])} | {fmt(row['p10_iou'])} |")
    lines += ['', f"Instance mIoU: {checks['instance_miou']:.6f}; Class mIoU: {checks['class_miou']:.6f}.", '',
              'Worst = minimum shape IoU per category. Median sample = lower middle object after sorting by IoU, then object ID.',
              'These samples are selected after evaluation for diagnosis; they are not unbiased display samples.',
              'Per-part pooled IoU sums intersections/unions across objects; it is diagnostic and is not official shape-averaged mIoU. Unobserved pooled parts are blank.',
              'A low score or confusion count alone does not establish the geometric cause of an error.']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    present = [(cat, rows) for cat, rows in sorted(grouped.items()) if rows]
    fig, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    axis.boxplot([[float(r['iou']) for r in rows] for _, rows in present])
    axis.set_xticks(range(1, len(present) + 1), [cat for cat, _ in present])
    axis.tick_params(axis='x', rotation=60)
    axis.set(ylabel='Shape mIoU', ylim=(0, 1), title='Per-object IoU distribution')
    fig.savefig(out / 'iou_distribution.png', dpi=150)
    plt.close(fig)
    if analysis is not None:
        matrix = np.asarray(analysis['confusion'], dtype=np.int64)
        if matrix.shape != (50, 50) or int(matrix.sum()) != checks['points']:
            raise ValueError('Confusion matrix does not match evaluated points')
        if not np.isclose(np.trace(matrix) / matrix.sum(), checks['accuracy'], atol=1e-9, rtol=0):
            raise ValueError('Confusion accuracy differs from per-object accuracy')
        part_rows = analysis['per_shape_parts']
        sizes = part_size_diagnostics(part_rows)
        write_table(out / 'part_size_diagnostics.csv', sizes, list(sizes[0]))
        write_table(out / 'per_shape_parts.csv', part_rows,
                    ['object_id', 'category', 'part', 'intersection', 'union', 'gt_points', 'pred_points', 'iou'])
        np.save(out / 'confusion_counts.npy', matrix)
        write_table(out / 'confusion_counts.csv',
                    [{'gt_part': i, **{str(j): int(matrix[i,j]) for j in range(50)}} for i in range(50)],
                    ['gt_part', *map(str, range(50))])
        parts = []
        for p in range(50):
            gt, pred, inter = int(matrix[p].sum()), int(matrix[:,p].sum()), int(matrix[p,p])
            union = gt + pred - inter
            parts.append({'part': p, 'gt_points': gt, 'pred_points': pred, 'intersection': inter,
                          'union': union, 'pooled_iou': inter / union if union else None})
        write_table(out / 'per_part.csv', parts,
                    ['part', 'gt_points', 'pred_points', 'intersection', 'union', 'pooled_iou'])
        errors = [{'gt_part': i, 'pred_part': j, 'points': int(matrix[i,j]),
                   'fraction_of_gt_part': float(matrix[i,j] / matrix[i].sum())}
                  for i in range(50) for j in range(50) if i != j and matrix[i,j]]
        errors.sort(key=lambda row: (-row['points'], row['gt_part'], row['pred_part']))
        write_table(out / 'part_confusions.csv', errors,
                    ['gt_part', 'pred_part', 'points', 'fraction_of_gt_part'])
        normalized = np.divide(matrix, matrix.sum(1, keepdims=True),
                               out=np.zeros((50,50), dtype=float), where=matrix.sum(1, keepdims=True) != 0)
        fig, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
        view = axis.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
        axis.set(xlabel='Predicted part', ylabel='GT part', title='Confusion (row normalized; absent rows = 0)')
        fig.colorbar(view, ax=axis)
        fig.savefig(out / 'confusion.png', dpi=150)
        plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True, help='evaluations/<eval_id> folder')
    args = parser.parse_args()
    metrics = json.loads((args.evaluation / 'metrics.json').read_text(encoding='utf-8'))
    with (args.evaluation / 'per_shape.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['points'] = int(row['points'])
        for key in ('accuracy', 'iou'):
            row[key] = float(row[key])
    print(export_analysis(args.evaluation, metrics, metrics['categories'], rows))


if __name__ == '__main__':
    main()
