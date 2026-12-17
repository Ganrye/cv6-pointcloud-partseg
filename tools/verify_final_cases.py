"""Independently verify the published final-model case exports.

This checker reads JSON/base64 and NPZ arrays only. It does not execute the
JavaScript, deserialize model checkpoints, train or run neural inference.
"""
from pathlib import Path
import argparse
import base64
import csv
import hashlib
import json

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / 'results/p4_final_20261216'
RAW_ROOT = REPO / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
NSAMPLES = 2048
CANONICAL_PARTS = {
    'Airplane': [0, 1, 2, 3], 'Bag': [4, 5], 'Cap': [6, 7],
    'Car': [8, 9, 10, 11], 'Chair': [12, 13, 14, 15],
    'Earphone': [16, 17, 18], 'Guitar': [19, 20, 21],
    'Knife': [22, 23], 'Lamp': [24, 25, 26, 27], 'Laptop': [28, 29],
    'Motorbike': [30, 31, 32, 33, 34, 35], 'Mug': [36, 37],
    'Pistol': [38, 39, 40], 'Rocket': [41, 42, 43],
    'Skateboard': [44, 45, 46], 'Table': [47, 48, 49],
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independently_measure(gt, pred, parts):
    """Use a whole-label confusion matrix, independently of the plotter."""
    matrix = np.bincount(gt.astype(np.int64) * 50 + pred.astype(np.int64), minlength=2500).reshape(50, 50)
    tp = np.diag(matrix)
    truth_counts = matrix.sum(axis=1)
    prediction_counts = matrix.sum(axis=0)
    union = truth_counts + prediction_counts - tp
    per_part = []
    for part in parts:
        per_part.append({
            'part': part, 'gt_points': int(truth_counts[part]),
            'predicted_points': int(prediction_counts[part]),
            'tp': int(tp[part]), 'fp': int(prediction_counts[part] - tp[part]),
            'fn': int(truth_counts[part] - tp[part]),
            'intersection': int(tp[part]), 'union': int(union[part]),
            'iou': float(tp[part] / union[part]) if union[part] else 1.0,
        })
    return {
        'shape_iou': float(np.mean([p['iou'] for p in per_part])),
        'accuracy': float(np.trace(matrix) / len(gt)),
        'errors': int(len(gt) - np.trace(matrix)), 'parts': per_part,
    }


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_csv_tables(analysis):
    with (PACKAGE / 'case_metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(analysis['cases']), 'Case CSV row count mismatch')
    for row, case in zip(rows, analysis['cases']):
        for key, value in row.items():
            expected = case[key]
            if isinstance(expected, (float, int)):
                require(abs(float(value) - expected) < 1e-12, 'Case CSV mismatch: ' + key)
            else:
                require(value == expected, 'Case CSV mismatch: ' + key)
    with (PACKAGE / 'part_metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected_rows = []
    for case in analysis['cases']:
        for old, new in zip(case['parts_before'], case['parts_final']):
            expected = {'case': case['case'], 'part': old['part'], 'gt_points': old['gt_points']}
            for prefix, metrics in [('baseline', old), ('final', new)]:
                for name in ('tp', 'fp', 'fn', 'iou'):
                    expected[prefix + '_' + name] = metrics[name]
            expected_rows.append(expected)
    require(len(rows) == len(expected_rows), 'Part CSV row count mismatch')
    for row, expected in zip(rows, expected_rows):
        require(row['case'] == expected['case'], 'Part CSV case mismatch')
        for key, value in expected.items():
            if key != 'case':
                require(abs(float(row[key]) - value) < 1e-12, 'Part CSV mismatch: ' + key)


def run():
    source_path = PACKAGE / 'source/demo_samples.js'
    analysis_path = PACKAGE / 'provenance/case_analysis.json'
    analysis = json.loads(analysis_path.read_text(encoding='utf-8'))
    content = source_path.read_bytes()
    source_sha = hashlib.sha256(content).hexdigest()
    git_blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    require(source_sha == analysis['source_sha256'], 'Source SHA256 mismatch')
    require(git_blob == analysis['source_git_blob'], 'Git blob SHA mismatch')
    text = content.decode('utf-8')
    require('GT, XYZ, XYZ+B+MLP, normals, normals+B+MLP' in text.splitlines()[0], 'Route mapping comment changed')
    start = text.index('{')
    dataset, consumed = json.JSONDecoder().raw_decode(text[start:])
    require(text[start+consumed:].strip() == ';', 'Unexpected executable suffix')
    require(dataset['total'] == 2874 == analysis['published_test_total'], 'Wrong test population')
    require(dataset['metrics'] == analysis['published_metrics'], 'Published aggregate metadata mismatch')
    ui_path = PACKAGE / 'source/demo.html'
    ui = ui_path.read_text(encoding='utf-8')
    require('sample.sets[0], sample.sets[1+2*route], sample.sets[2+2*route]' in ui,
            'Companion viewer route-index mapping differs')
    require('let route = 0' in ui and 'PointNet + 局部复判 + MLP 裁决' in ui,
            'Companion viewer final-model description differs')
    evaluation_path = PACKAGE / 'source/xyz_b_mlp_evaluation.md'
    evaluation = evaluation_path.read_text(encoding='utf-8')
    require('| 纯 XYZ | 局部复判＋MLP | 84.198%' in evaluation,
            'XYZ final aggregate differs from companion report')
    require('| XYZ＋法向量 | 局部复判＋MLP | 84.429%' in evaluation,
            'Normals final aggregate differs from companion report')
    require(round(100 * dataset['metrics'][1][0], 3) == 84.198 and
            round(100 * dataset['metrics'][3][0], 3) == 84.429,
            'Packed metadata final scores do not match the documented route order')

    decoded = {}
    for category, group in dataset['categories'].items():
        require(group['parts'] == CANONICAL_PARTS[category], 'Legal category parts mismatch')
        for item in group['cases']:
            raw = base64.b64decode(item['data'], validate=True)
            require(len(raw) == NSAMPLES * 11, 'Invalid paired data length')
            coords_int16 = np.frombuffer(raw[:NSAMPLES*6], dtype='<i2').reshape(NSAMPLES, 3).copy()
            labels = np.frombuffer(raw[NSAMPLES*6:], dtype=np.uint8).reshape(5, NSAMPLES).copy()
            require(np.isin(labels, group['parts']).all(), 'Invalid part label')
            require(item['id'] not in decoded, 'Duplicate published object ID')
            decoded[item['id']] = (category, coords_int16, labels, hashlib.sha256(raw).hexdigest())
    require(len(decoded) == analysis['source_published_cases'] == 48, 'Published case count mismatch')
    require(analysis['route'] == 'XYZ', 'Selected analysis route is not XYZ')
    test = json.loads((RAW_ROOT / 'train_test_split/shuffled_test_file_list.json').read_text(encoding='utf-8'))
    test_ids = {'/'.join(v.replace('\\', '/').split('/')[-2:]) for v in test}
    results = []
    for item in analysis['cases']:
        object_id = item['object_id']
        category, int16, labels, packed_hash = decoded[object_id]
        gt, initial, final = labels[:3]
        parts = CANONICAL_PARTS[category]
        require(item['route'] == 'XYZ' and category == item['category'], 'Selected case route/category mismatch')
        require(packed_hash == item['packed_bytes_sha256'], 'Packed sample SHA mismatch')
        path = PACKAGE / 'data' / (item['case'] + '.npz')
        with np.load(path, allow_pickle=False) as archive:
            values = {name: archive[name].copy() for name in archive.files}
        require(str(values['object_id'].item()) == object_id, 'NPZ object ID mismatch')
        for name, row in [('truth', 0), ('baseline', 1), ('final', 2), ('baseline_normals', 3), ('final_normals', 4)]:
            require(np.array_equal(values[name], labels[row]), 'NPZ label-set mapping mismatch: ' + name)
        require(np.array_equal(values['packed_points'], int16.astype(np.float32) / np.float32(32767)), 'Packed point mapping mismatch')

        raw_path = RAW_ROOT / (object_id + '.txt')
        raw = np.loadtxt(raw_path, dtype=np.float32)
        xyz = raw[:, :3].copy()
        centered = xyz - xyz.mean(axis=0)
        normalized = centered / np.sqrt((centered * centered).sum(axis=1)).max()
        sample_key = ('sha256-mt19937-choice-replacement-v1|42|' + object_id).encode()
        derived_seed = int.from_bytes(hashlib.sha256(sample_key).digest()[:4], 'little')
        indices = np.random.RandomState(derived_seed).choice(len(raw), size=NSAMPLES, replace=True)
        recovered_gt = raw[indices, -1].astype(np.uint8)
        recovered_points = normalized[indices]
        require(object_id in test_ids, 'Selected object is not in test split')
        require(np.array_equal(recovered_gt, gt), 'Raw GT/sampling order mismatch')
        require(np.array_equal(indices, values['sample_indices']), 'Saved sampling index mismatch')
        require(np.array_equal(recovered_points, values['points']), 'Saved float32 XYZ differs from raw reconstruction')
        coordinate_error = float(np.abs(recovered_points-values['packed_points']).max())
        require(coordinate_error <= 1.1/32767, 'Raw/packed coordinate error too large')
        provenance = item['coordinate_source']
        require(provenance['mode'] == 'restored_float32_from_verified_raw_sampling' and provenance['gt_exact'], 'Coordinate provenance mismatch')
        require(sha256(raw_path) == provenance['raw_sha256'], 'Raw object checksum mismatch')
        require(provenance['sampling_seed'] == 42 and provenance['sampling_method'] == 'sha256-mt19937-choice-replacement-v1', 'Sampling metadata mismatch')
        require(abs(coordinate_error-provenance['max_abs_packed_coordinate_error']) < 1e-12, 'Quantization error metadata mismatch')
        old = independently_measure(gt, initial, parts)
        new = independently_measure(gt, final, parts)
        for value, expected in [(old['shape_iou'], item['baseline_iou']), (new['shape_iou'], item['final_iou']),
                                (old['accuracy'], item['baseline_accuracy']), (new['accuracy'], item['final_accuracy']),
                                (100*(new['shape_iou']-old['shape_iou']), item['delta_iou_pp'])]:
            require(abs(value-expected) < 1e-12, 'Metric mismatch')
        require(old['parts'] == item['parts_before'] and new['parts'] == item['parts_final'], 'Per-part statistics mismatch')
        corrected = (initial != gt) & (final == gt)
        harmed = (initial == gt) & (final != gt)
        counts = {'corrected': int(corrected.sum()), 'newly_harmed': int(harmed.sum()),
                  'both_right': int(((initial == gt) & (final == gt)).sum()),
                  'both_wrong': int(((initial != gt) & (final != gt)).sum())}
        require(sum(counts.values()) == NSAMPLES, 'Point-state partition mismatch')
        require(np.array_equal(corrected, values['corrected']) and np.array_equal(harmed, values['harmed']), 'Saved change-mask mismatch')
        for key, value in counts.items():
            require(value == item[key], 'Point-state count mismatch: ' + key)
        require(old['errors'] == item['baseline_errors'] and new['errors'] == item['final_errors'], 'Error count mismatch')
        require(old['errors']-new['errors'] == counts['corrected']-counts['newly_harmed'], 'Net correction identity mismatch')
        focus_checks = {}
        if item['case'] == 'F01_Lamp_gain':
            require(int((gt == 26).sum()) == 51, 'Lamp focus-part size mismatch')
            require(int(((gt == 26) & (initial == 26)).sum()) == 0, 'Lamp initial TP mismatch')
            require(int(((gt == 26) & (final == 26)).sum()) == 50, 'Lamp final TP mismatch')
            focus_checks = {'part': 26, 'gt_points': 51, 'initial_tp': 0, 'final_tp': 50}
        elif item['case'] == 'F02_Bag_harm':
            gt5_to4 = int((harmed & (gt == 5) & (final == 4)).sum())
            initial_fp = int(((gt != 4) & (initial == 4)).sum())
            final_fp = int(((gt != 4) & (final == 4)).sum())
            require(gt5_to4 == 43 == counts['newly_harmed'], 'Bag new harm transition mismatch')
            require(initial_fp == 38 and final_fp == 81, 'Bag false-positive count mismatch')
            focus_checks = {'part': 4, 'newly_harmed_gt5_to_pred4': gt5_to4, 'initial_fp': initial_fp, 'final_fp': final_fp}
        results.append({'case': item['case'], 'object_id': object_id, 'status': 'pass', 'npz_sha256': sha256(path),
                        'gt_exact': True, 'float32_points_exact': True, 'sampling_indices_exact': True,
                        'derived_sampling_seed': derived_seed, 'max_abs_packed_coordinate_error': coordinate_error,
                        'baseline_iou': old['shape_iou'], 'final_iou': new['shape_iou'],
                        'baseline_errors': old['errors'], 'final_errors': new['errors'], **counts,
                        'focus_checks': focus_checks})
    verify_csv_tables(analysis)
    report = {'status': 'pass', 'csv_tables_checked': ['case_metrics.csv', 'part_metrics.csv'], 'method': 'Independent JSON/base64 decoding, canonical legal-label validation, SHA-derived raw float32 resampling, confusion-matrix metric recomputation and CSV consistency checks.',
              'source_sha256': source_sha, 'source_git_blob': git_blob, 'source_commit_from_record': analysis['source_commit'],
              'companion_source_sha256': {'demo.html': sha256(ui_path), 'xyz_b_mlp_evaluation.md': sha256(evaluation_path)},
              'route_mapping_evidence': {'viewer_initial_route': 0,
                                         'viewer_GT_initial_final_expression': 'sample.sets[0], sample.sets[1+2*route], sample.sets[2+2*route]',
                                         'viewer_final_model_title': 'PointNet + 局部复判 + MLP 裁决',
                                         'documented_XYZ_final_instance_miou_percent': 84.198,
                                         'documented_normals_final_instance_miou_percent': 84.429},
              'published_cases_label_checked': len(decoded), 'selected_route': 'XYZ',
              'label_set_order': ['GT', 'XYZ_initial', 'XYZ_refiner_MLP_final', 'normals_initial', 'normals_refiner_MLP_final'],
              'cases': results,
              'limits': ['Full-test aggregate metrics are metadata from the teammate export; this check does not reproduce the 2874-object full evaluation.',
                         'No neural inference or checkpoint validation is performed; final-stage semantics follow the published export header and repository provenance.',
                         'Selected cases are post-hoc examples from 48 published demonstration cases, not a fresh random or unbiased sample.',
                         'Source packed XYZ has int16 quantization; selected plotted float32 XYZ is independently reconstructed from local raw objects with exact GT/order alignment.'],
              'mismatches': []}
    destination = PACKAGE / 'provenance/independent_data_check.json'
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'pass', 'report': str(destination), 'cases': results}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=RAW_ROOT)
    args = parser.parse_args()
    RAW_ROOT = args.raw_root
    run()
