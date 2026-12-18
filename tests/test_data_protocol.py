import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_utils.ShapeNetDataLoader import PartNormalDataset, load_part_splits


class DataProtocolTests(unittest.TestCase):
    def test_disjoint_membership_and_fixed_xyz_normal_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'synsetoffset2category.txt').write_text('Airplane 02691156\n')
            (root / 'train_test_split').mkdir()
            (root / '02691156').mkdir()
            for split, ids in {'train': ['train', 'shared'], 'val': ['val', 'shared'],
                               'test': ['test', 'shared']}.items():
                (root / 'train_test_split' / f'shuffled_{split}_file_list.json').write_text(
                    json.dumps([f'shape_data/02691156/{name}' for name in ids]))
            xyz = np.arange(60, dtype=np.float32).reshape(20, 3)
            normals = np.tile([0, 0, 1], (20, 1))
            labels = (np.arange(20) % 4).reshape(-1, 1)
            for name in ('train', 'val', 'test', 'shared'):
                np.savetxt(root / '02691156' / f'{name}.txt', np.c_[xyz, normals, labels])
            splits, _ = load_part_splits(root)
            self.assertFalse(splits['train'] & splits['val'])
            self.assertFalse(splits['train'] & splits['test'])
            self.assertFalse(splits['val'] & splits['test'])
            self.assertIn('02691156/shared', splits['test'])
            plain = PartNormalDataset(root=root, split='test', npoints=16, eval_seed=7)
            normal = PartNormalDataset(root=root, split='test', npoints=16, eval_seed=7, normal_channel=True)
            first = plain[0]
            plain[1]  # Reading another object must not change the first sample.
            np.random.seed(500)
            np.random.rand(100)
            again, extra = plain[0], normal[0]
            np.testing.assert_array_equal(first[0], again[0])
            np.testing.assert_array_equal(first[2], again[2])
            np.testing.assert_array_equal(first[0], extra[0][:, :3])
            np.testing.assert_array_equal(first[2], extra[2])
            indexed = PartNormalDataset(root=root, split='test', npoints=16, eval_seed=7, return_source=True)
            points, _, truth, source = indexed[0]
            np.testing.assert_array_equal(points, first[0])
            np.testing.assert_array_equal(truth, labels[source, 0])
            refs = PartNormalDataset(root=root, split='train', npoints=16, eval_seed=42)
            bank_indices = refs.sample(0, fixed=True)[3]
            np.random.rand(25)
            np.testing.assert_array_equal(refs.sample(0, fixed=True)[3], bank_indices)


if __name__ == '__main__':
    unittest.main()
