"""ShapeNetPart loading with disjoint splits and reproducible evaluation sampling."""
import hashlib
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

SPLIT_POLICY = 'test-val-train-priority-v1'
EVAL_SAMPLING_METHOD = 'sha256-mt19937-choice-replacement-v1'


def pc_normalize(pc):
    centered = pc - np.mean(pc, axis=0)
    radius = np.max(np.sqrt(np.sum(centered ** 2, axis=1)))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Point cloud must have finite XYZ coordinates and a nonzero radius')
    return centered / radius


def load_part_splits(root):
    """Preserve test, remove test members from val, then remove both from train."""
    root = Path(root)
    raw = {}
    for split in ('train', 'val', 'test'):
        with (root / 'train_test_split' / f'shuffled_{split}_file_list.json').open() as stream:
            items = json.load(stream)
        raw[split] = {'/'.join(item.replace('\\', '/').split('/')[-2:]) for item in items}
    splits = {
        'test': raw['test'],
        'val': raw['val'] - raw['test'],
        'train': raw['train'] - raw['val'] - raw['test'],
    }
    splits['trainval'] = splits['train'] | splits['val']
    summary = {
        'policy': SPLIT_POLICY,
        'raw_counts': {s: len(raw[s]) for s in raw},
        'effective_counts': {s: len(splits[s]) for s in splits},
        'removed_counts': {s: len(raw[s]) - len(splits[s]) for s in raw},
        'raw_overlaps': {f'{a}/{b}': len(raw[a] & raw[b])
                         for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))},
        'membership_sha256': {s: hashlib.sha256('\n'.join(sorted(splits[s])).encode()).hexdigest()
                              for s in ('train', 'val', 'test')},
    }
    return splits, summary


class PartNormalDataset(Dataset):
    def __init__(self, root='./data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
                 npoints=2500, split='train', class_choice=None, normal_channel=False,
                 eval_seed=42, return_source=False):
        if split not in ('train', 'val', 'test', 'trainval'):
            raise ValueError(f'Unknown split: {split}')
        if npoints <= 0:
            raise ValueError('npoints must be positive')
        if not 0 <= eval_seed < 2 ** 32:
            raise ValueError('eval_seed must be between 0 and 2**32 - 1')
        self.npoints = npoints
        self.root = str(root)
        self.split = split
        self.normal_channel = normal_channel
        self.eval_seed = eval_seed
        self.return_source = return_source
        self.eval_sampling = {'method': EVAL_SAMPLING_METHOD, 'seed': eval_seed,
                              'npoints': npoints, 'replace': True}
        self.catfile = str(Path(root) / 'synsetoffset2category.txt')
        with open(self.catfile) as stream:
            self.cat = dict(line.split() for line in stream if line.strip())
        self.classes_original = dict(zip(self.cat, range(len(self.cat))))
        if class_choice is not None:
            self.cat = {cat: folder for cat, folder in self.cat.items() if cat in class_choice}
        self.classes = {cat: self.classes_original[cat] for cat in self.cat}
        splits, self.split_summary = load_part_splits(root)
        selected = splits[split]
        self.meta = {}
        self.datapath = []
        for cat, folder in self.cat.items():
            files = sorted((Path(root) / folder).glob('*.txt'))
            self.meta[cat] = [str(path) for path in files if f'{folder}/{path.stem}' in selected]
            self.datapath.extend((cat, path) for path in self.meta[cat])
        kept_folders = set(self.cat.values())
        expected = {item for item in selected if item.split('/')[0] in kept_folders}
        available = {self.object_id(path) for _, path in self.datapath}
        missing = expected - available
        if missing:
            raise FileNotFoundError(f'{split}: missing {len(missing)} object files: {sorted(missing)[:3]}')
        self.seg_classes = {'Earphone': [16, 17, 18], 'Motorbike': [30, 31, 32, 33, 34, 35],
                            'Rocket': [41, 42, 43], 'Car': [8, 9, 10, 11], 'Laptop': [28, 29],
                            'Cap': [6, 7], 'Skateboard': [44, 45, 46], 'Mug': [36, 37],
                            'Guitar': [19, 20, 21], 'Bag': [4, 5], 'Lamp': [24, 25, 26, 27],
                            'Table': [47, 48, 49], 'Airplane': [0, 1, 2, 3], 'Pistol': [38, 39, 40],
                            'Chair': [12, 13, 14, 15], 'Knife': [22, 23]}
        self.cache = {}
        self.cache_size = 20000

    @staticmethod
    def object_id(path):
        path = Path(path)
        return f'{path.parent.name}/{path.stem}'

    def __getitem__(self, index):
        sample = self.sample(index, fixed=self.split in ('val', 'test'))
        return sample if self.return_source else sample[:3]

    def sample(self, index, *, fixed):
        """Include original indices so duplicate draws can share a geometric prediction."""
        if index in self.cache:
            point_set, cls, seg = self.cache[index]
        else:
            cat, path = self.datapath[index]
            data = np.loadtxt(path, dtype=np.float32)
            point_set = data[:, :6 if self.normal_channel else 3].copy()
            # Normalize once before caching; repeated reads must not mutate cached XYZ.
            point_set[:, :3] = pc_normalize(point_set[:, :3])
            cls = np.array([self.classes[cat]], dtype=np.int32)
            seg = data[:, -1].astype(np.int32)
            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls, seg)
        if fixed:
            identity = self.object_id(self.datapath[index][1])
            key = f'{EVAL_SAMPLING_METHOD}|{self.eval_seed}|{identity}'
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'little')
            rng = np.random.RandomState(seed)
            choice = rng.choice(len(seg), self.npoints, replace=True)
        else:
            choice = np.random.choice(len(seg), self.npoints, replace=True)
        return point_set[choice], cls.copy(), seg[choice], choice

    def __len__(self):
        return len(self.datapath)
