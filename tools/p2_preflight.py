"""Audit actual ShapeNetPart inputs and save the local environment record."""
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_utils.ShapeNetDataLoader import PartNormalDataset


def main():
    root = ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
    datasets = {split: PartNormalDataset(root=root, split=split, npoints=2048, eval_seed=42)
                for split in ('train', 'val', 'test')}
    identities = {split: {data.object_id(path) for _, path in data.datapath}
                  for split, data in datasets.items()}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if identities[a] & identities[b]:
            raise AssertionError(f'Overlap: {a}/{b}')
    counts, samples = {}, []
    for split, data in datasets.items():
        counts[split] = {category: len(paths) for category, paths in data.meta.items()}
        if len(counts[split]) != 16 or not all(counts[split].values()):
            raise AssertionError(f'{split} missing categories')
        seen = set()
        for index, (category, path) in enumerate(data.datapath):
            if category in seen:
                continue
            seen.add(category)
            raw = np.loadtxt(path, dtype=np.float32)
            if raw.ndim != 2 or raw.shape[1] != 7 or not np.isfinite(raw).all():
                raise AssertionError(path)
            if not set(raw[:, -1].astype(int)) <= set(data.seg_classes[category]):
                raise AssertionError(f'Unexpected labels: {path}')
            points, _, labels = data[index]
            if points.shape != (2048, 3) or labels.shape != (2048,):
                raise AssertionError(path)
            samples.append({'split': split, 'object_id': data.object_id(path),
                            'raw_points': len(raw), 'valid_labels': True})
    plain = datasets['val']
    normal = PartNormalDataset(root=root, split='val', npoints=2048, eval_seed=42, normal_channel=True)
    first, second, extra = plain[0], plain[0], normal[0]
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[0], extra[0][:, :3])
    np.testing.assert_array_equal(first[2], extra[2])
    record = {'python': sys.version, 'interpreter': sys.executable, 'platform': platform.platform(),
              'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(0), 'dataset_root': str(root),
              'counts': {split: len(data) for split, data in datasets.items()},
              'per_category_counts': counts, 'split_protocol': datasets['train'].split_summary,
              'representative_sample_checks': samples, 'checked_files': len(samples),
              'sampling_match_xyz_normals': True,
              'scope': 'all split memberships; one point-file per category per split, not every file'}
    destination = ROOT / 'log/p2_preflight'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'audit.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({key: record[key] for key in ('interpreter', 'gpu', 'counts', 'checked_files',
                                                'sampling_match_xyz_normals')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
