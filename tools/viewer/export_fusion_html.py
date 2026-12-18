"""Export the paired XYZ experiments and separate historical normals comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.viewer.export_p3_html import analyze, export, pack_cloud, read_run, representative_ids
from tools.viewer.view_p3 import ROOT, load_arrays, read_csv


LOG = ROOT / 'log/part_seg'
DATA = LOG / 'pointplus/cache/test'
PRUNE = ROOT / 'research/xyz_four_prune_20261218'
MLP = ROOT / 'research/gate_iou_20261217'
NORMALS = [
    LOG / 'P3_offline_20261216/XYZ_normals/evaluations/20261216T092241025838Z_60ff5f',
    LOG / 'normals_local_gate_20261201/mlp/evaluations/20261201T122140167023Z_8878b0',
]
MODELS = [
    ['基线', 'PointNet 基线', '仅 XYZ'],
    ['MLP', '局部复判 + MLP', 'PointNet 初判 · 40 维 MLP 裁决'],
    ['四专家', '四专家门控与双分支几何融合', '仅 XYZ · 统一镜像校正与小部件概率调节'],
    ['基线', 'PointNet 基线', 'XYZ + 法向量'],
    ['复判', '局部复判 + MLP 裁决', 'XYZ + 法向量 · 40 维 MLP'],
]
ROUTES = ['仅 XYZ', 'XYZ + 法向量']
PAIRS = [[0, 2], [3, 4]]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def checked_predictions(name, key, digest):
    path = PRUNE / 'cache' / name
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'Prediction checksum mismatch: {path}')
    with np.load(path) as z:
        return z[key]


def xyz_predictions(meta, categories):
    audit = read_json(PRUNE / 'verified.json')
    first = checked_predictions('test_first.npz', 'point', audit['sources']['test']['cache'])
    final = checked_predictions('test_extra.npz', 'shared_shape', audit['checked']['test']['extra'])
    with np.load(MLP / 'cache/paired_predictions.npz') as z:
        mlp = z['original']
    # The trained gates store local indices. The 40-D archive already uses global part IDs.
    parts = np.full((16, 6), -1, dtype=np.int16)
    for i, labels in enumerate(meta['parts']):
        parts[i, :len(labels)] = labels
    cat = categories[:, None]
    if first.shape != (2874, 2048, 6) or final.shape != mlp.shape or mlp.shape != (2874, 2048):
        raise ValueError('Unexpected XYZ prediction shape')
    return parts[cat, first.argmax(-1)], mlp, parts[cat, final]


def write_fusion(paths, out, per_category):
    meta = read_json(DATA / 'objects.json')
    objects = meta['objects']
    ids = [oid for oid, _ in objects]
    xyz, truth, categories = [np.load(DATA / f'{key}.npy', mmap_mode='r') for key in ('x', 'y', 'c')]
    if len(objects) != 2874 or len(set(ids)) != len(objects) or len(categories) != len(objects):
        raise ValueError('Expected 2,874 distinct test objects')
    predictions = list(xyz_predictions(meta, categories))
    normals = [read_run(path, True) for path in paths]
    sampling = read_json(MLP / 'paired/summary.json')['audit']['sampling']
    if any(protocol != (sampling, 1) or entries.keys() != set(ids) for protocol, entries, _ in normals):
        raise ValueError('Test sampling or IDs differ')
    predictions.extend(np.empty(truth.shape, dtype=np.uint8) for _ in normals)
    totals = {(c, k): [[0, 0., 0, 0] for _ in MODELS]
              for c, parts in zip(meta['categories'], meta['parts']) for k in parts}
    runs = [{} for _ in MODELS]
    counts, records = {}, {}
    correct_count = np.zeros(len(MODELS), dtype=np.int64)
    small_iou = np.zeros(len(MODELS))
    missed = np.zeros(len(MODELS), dtype=np.int64)
    small_n = 0
    for i, (oid, category) in enumerate(objects):
        c = categories[i]
        if meta['categories'][c] != category:
            raise ValueError(f'Category mismatch: {oid}')
        clouds = [dict(points=xyz[i], truth=truth[i], prediction=p[i]) for p in predictions[:3]]
        rows = [None] * 3
        for j, (path, (_, entries, scores)) in enumerate(zip(paths, normals), 3):
            cloud = load_arrays(path, entries[oid])
            predictions[j][i] = cloud['prediction']
            clouds.append(cloud)
            rows.append(scores[oid])
        values, correct = analyze(oid, category, clouds, rows, meta['parts'][c], totals)
        correct_count += np.sum(correct, axis=1)
        for k in meta['parts'][c]:
            gt = truth[i] == k
            if 0 < gt.sum() <= 102:
                found = np.stack([p[i] == k for p in predictions])
                small_iou += (found & gt).sum(1) / (found | gt).sum(1)
                missed += ~found.any(1)
                small_n += 1
        for run, value in zip(runs, values):
            run[oid] = dict(category=category, iou=value)
        changes = [[int((~correct[a] & correct[b]).sum()), int((correct[a] & ~correct[b]).sum())]
                   for a, b in PAIRS]
        counts[category] = counts.get(category, 0) + 1
        records[oid] = dict(object_id=oid, category=category, number=counts[category],
                            scores=values, changes=changes)

    summary = []
    for j, run in enumerate(runs):
        scores = np.array([r['iou'] for r in run.values()])
        summary.append(dict(instance=float(scores.mean()), accuracy=float(correct_count[j] / truth.size),
                            category=float(np.mean([scores[categories == c].mean() for c in range(16)])),
                            small=float(small_iou[j] / small_n), missed=int(missed[j]),
                            absent_fp=sum(stats[j][3] for stats in totals.values())))
    reference = next(r for r in read_csv(PRUNE / 'test_paired.csv') if r['method'] == 'shared_shape')
    if small_n != 681 or any(abs(value * (1 if k in ('missed', 'absent_fp') else 100)
                                 - float(reference[k])) > 1e-8 for k, value in summary[2].items()):
        raise ValueError('Recomputed four-expert metrics disagree with the audited test results')

    selected = representative_ids(runs[0], runs[2], per_category)
    lookup = {oid: i for i, oid in enumerate(ids)}
    samples = []
    for slot, oid in enumerate(sorted(selected)):
        i = lookup[oid]
        samples.append(records[oid])
        encoded = pack_cloud(xyz[i], truth[i], [p[i] for p in predictions])
        out.write(f'<script id="cloud-{slot}" type="application/octet-stream">{encoded}</script>\n')
    parts = [dict(category=c, part=k, stats=stats) for (c, k), stats in sorted(totals.items())]
    data = dict(objects=samples, pairs=PAIRS, parts=parts, models=MODELS, routes=ROUTES,
                metrics=summary, total=len(objects), small=small_n, method='shared_shape')
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    out.write('<script id="gallery-index" type="application/json">' + encoded.replace('<', r'\u003c') + '</script>\n')
    print(f'{len(samples)}/{len(objects)} objects', summary[:3])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/index.html')
    parser.add_argument('--per-category', type=int, default=10, help='0 embeds all test objects')
    args = parser.parse_args()
    if args.per_category < 0 or args.output.suffix.lower() != '.html' or args.output.resolve() == ROOT / 'assets/p3_gallery.html':
        parser.error('Choose a non-negative limit and a separate HTML output')
    export(NORMALS, args.output, args.per_category, writer=write_fusion)
