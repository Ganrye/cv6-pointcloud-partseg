"""Build a standalone point-cloud gallery from two or four aligned evaluations."""
import argparse
import base64
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.viewer.view_p3 import ROOT, gallery_template, indexed, load_arrays, read_csv


DEFAULT_OUTPUT = ROOT / 'deliverables/p3_gallery.html'
SOURCE = '<script id="gallery-source">'
OFFLINE = """<script>
async function loadMetadata(){
  return JSON.parse(document.getElementById('gallery-index').textContent);
}
function cloudData(index){
  return document.getElementById('cloud-'+index).textContent;
}
"""
DECODER = """
async function loadCloud(row){
  if(!window.DecompressionStream)throw Error('请使用新版 Chrome、Edge 或 Firefox 打开本文件。');
  const encoded = cloudData(row.index);
  const bytes = Uint8Array.from(atob(encoded), c=>c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const raw = new Uint8Array(await new Response(stream).arrayBuffer());
  const n = 2048, view = new DataView(raw.buffer);
  if(raw.length!==(13+row.scores.length)*n)throw Error('点云数据不完整');
  const points = Array.from({length:n},(_,j)=>[0,4,8].map(k=>view.getFloat32(12*j+k,true)));
  const labels = row.scores.map((_,j)=>raw.subarray((13+j)*n,(14+j)*n));
  return {points,truth:raw.subarray(12*n,13*n),labels};
}
</script>
"""


def pack_cloud(points, truth, predictions):
    """Store XYZ once as float32, followed by GT and one uint8 array per model."""
    raw = points.astype('<f4', copy=False).tobytes() + np.stack([truth, *predictions]).astype('u1').tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode('ascii')


def read_run(path, normal):
    config = json.loads((path / 'config.json').read_text(encoding='utf-8-sig'))['args']
    sampling = json.loads((path / 'metrics.json').read_text(encoding='utf-8-sig'))['eval_sampling']
    if config['normal'] != normal or sampling['npoints'] != 2048:
        raise ValueError(f'Unexpected input type or point count: {path}')
    entries = indexed(read_csv(path / 'all_predictions/manifest.csv'))
    scores = indexed(read_csv(path / 'per_shape.csv'))
    if not entries or entries.keys() != scores.keys():
        raise ValueError(f'Incomplete predictions: {path}')
    return (sampling, config['num_votes']), entries, scores


def analyze(identity, category, arrays, scores, parts, totals):
    points, truth = arrays[0]['points'], arrays[0]['truth']
    if points.shape != (2048, 3) or not np.isfinite(points).all() or truth.shape != (2048,):
        raise ValueError(f'Invalid point cloud: {identity}')
    if not np.isin(truth, parts).all():
        raise ValueError(f'Invalid ground truth: {identity}')
    correct, ious = [], []
    for j, (cloud, row) in enumerate(zip(arrays, scores)):
        if not np.array_equal(points, cloud['points']) or not np.array_equal(truth, cloud['truth']):
            raise ValueError(f'Point or GT mismatch: {identity}')
        pred = cloud['prediction']
        if (pred.shape != truth.shape or not np.isin(pred, parts).all() or
                (row is not None and row['category'] != category)):
            raise ValueError(f'Invalid predictions: {identity}')
        correct.append(pred == truth)
        values = []
        for part in parts:
            gt, found = truth == part, pred == part
            union = np.count_nonzero(gt | found)
            iou = np.count_nonzero(gt & found) / union if union else 1.0
            values.append(iou)
            stats = totals[(category, part)][j]
            if gt.any():
                stats[0] += 1
                stats[1] += iou
                stats[2] += int(not found.any())
            else:
                stats[3] += int(found.any())
        ious.append(sum(values) / len(values))
        if row is not None and (abs(ious[-1] - float(row['iou'])) > 1e-9 or
                abs(correct[-1].mean() - float(row['accuracy'])) > 1e-9):
            raise ValueError(f'Prediction metrics disagree: {identity}')
    return ious, correct


def representative_ids(first, second, limit):
    """Keep up to five change quantiles, then add the best remaining final IoUs."""
    if not limit:
        return set(first)
    groups = {}
    for identity, row in first.items():
        delta = float(second[identity]['iou']) - float(row['iou'])
        groups.setdefault(row['category'], []).append((delta, identity))
    selected = set()
    for group in groups.values():
        group.sort()
        n = len(group)
        ranks = [(n - 1) // 2] if limit == 1 else np.linspace(0, n - 1, min(n, limit, 5), dtype=int)
        selected.update(group[i][1] for i in ranks)
        if limit > len(ranks):
            remaining = [identity for _, identity in group if identity not in selected]
            remaining.sort(key=lambda identity: (-float(second[identity]['iou']), identity))
            selected.update(remaining[:limit-len(ranks)])
    return selected


def write_data(paths, out, per_category):
    runs = [read_run(p, i % 2 == 1) for i, p in enumerate(paths)]
    protocol, entries, _ = runs[0]
    if any(cfg != protocol or rows.keys() != entries.keys() for cfg, rows, _ in runs):
        raise ValueError('Object IDs, sampling or vote counts differ')
    parts = {}
    for row in read_csv(paths[0] / 'analysis/per_shape_parts.csv'):
        parts.setdefault(row['category'], set()).add(int(row['part']))
    totals = {(c, k): [[0, 0., 0, 0] for _ in paths] for c in parts for k in sorted(parts[c])}
    pairs = [[0, 2], [1, 3], [0, 1]] if len(paths) == 4 else [[0, 1]]
    selected = representative_ids(runs[0][2], runs[pairs[0][1]][2], per_category)
    counts = {}
    objects = []
    for i, identity in enumerate(sorted(entries)):
        category = entries[identity]['category']
        arrays = [load_arrays(p, run[1][identity]) for p, run in zip(paths, runs)]
        scores, correct = analyze(identity, category, arrays, [r[2][identity] for r in runs],
                                  sorted(parts[category]), totals)
        # All objects contribute to the summary. Only selected clouds are embedded.
        counts[category] = counts.get(category, 0) + 1
        if identity not in selected:
            continue
        changes = [[np.count_nonzero(~correct[a] & correct[b]), np.count_nonzero(correct[a] & ~correct[b])]
                   for a, b in pairs]
        slot = len(objects)
        objects.append(dict(object_id=identity, category=category, number=counts[category],
                            scores=scores, changes=changes))
        encoded = pack_cloud(arrays[0]['points'], arrays[0]['truth'], [a['prediction'] for a in arrays])
        out.write(f'<script id="cloud-{slot}" type="application/octet-stream">{encoded}</script>\n')
    rows = [dict(category=c, part=k, stats=stats) for (c, k), stats in sorted(totals.items())]
    data = json.dumps(dict(objects=objects, pairs=pairs, parts=rows), separators=(',', ':'), allow_nan=False)
    out.write('<script id="gallery-index" type="application/json">' + data.replace('<', r'\u003c') + '</script>\n')
    print(f'{len(objects)}/{len(entries)} objects, {len(rows)} parts, {len(paths)} predictions per object')


def standalone_template():
    template = gallery_template()
    if template.count(SOURCE) != 1:
        raise ValueError('Missing or ambiguous gallery data source')
    head, code = template.split(SOURCE)
    tail = code.split('</script>', 1)[1]
    head = head.replace('<title>', '<meta http-equiv="Content-Security-Policy" '
                        'content="default-src \'none\'; script-src \'unsafe-inline\'; '
                        'style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'"><title>')
    return head, DECODER + tail


def export(paths, output, per_category=5, *, writer=write_data):
    head, tail = standalone_template()
    head = head.replace('<title>', '<title>离线版 · ')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / 'offline.html'
        with staging.open('w', encoding='utf-8', newline='\n') as out:
            out.write(head)
            writer(paths, out, per_category)
            out.write(OFFLINE + tail)
        staging.replace(output)
    print(f'{output.stat().st_size:,} bytes: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz', type=Path, required=True, help='XYZ baseline evaluation with all_predictions')
    parser.add_argument('--normals', type=Path, required=True, help='XYZ + normals baseline evaluation')
    parser.add_argument('--xyz-final', type=Path, help='XYZ refiner + MLP evaluation')
    parser.add_argument('--normals-final', type=Path, help='XYZ + normals refiner + MLP evaluation')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--per-category', type=int, default=5, help='Examples per class (default 5, 0 for all)')
    args = parser.parse_args()
    if args.per_category < 0:
        parser.error('--per-category must be non-negative')
    if args.output.suffix.lower() != '.html' or args.output.resolve() == ROOT / 'assets/p3_gallery.html':
        parser.error('Choose an output HTML file separate from the source template')
    if bool(args.xyz_final) != bool(args.normals_final):
        parser.error('Supply both final evaluations or neither')
    paths = [args.xyz, args.normals]
    if args.xyz_final:
        paths.extend([args.xyz_final, args.normals_final])
    export(paths, args.output, args.per_category)
