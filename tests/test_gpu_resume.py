"""End-to-end training-entry check on a tiny real-data subset, not a metric run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import train_partseg
from data_utils.ShapeNetDataLoader import PartNormalDataset

DATA = train_partseg.ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'


@unittest.skipUnless(torch.cuda.is_available() and DATA.is_dir(), 'requires local CUDA and ShapeNetPart')
class GPUResumeTests(unittest.TestCase):
    def test_real_pointnet_continuous_and_resumed_next_epoch_match(self):
        def tiny_dataset(*args, **kwargs):
            data = PartNormalDataset(*args, **kwargs)
            data.datapath = data.datapath[:8]
            return data

        def run(directory, epochs, resume=False):
            args = ['--log_dir', str(directory), '--epoch', str(epochs), '--batch_size', '4',
                    '--npoint', '128', '--seed', '17', '--num_workers', '0', '--deterministic']
            if resume:
                args.append('--resume')
            with patch.object(train_partseg, 'PartNormalDataset', side_effect=tiny_dataset):
                train_partseg.main(train_partseg.parse_args(args))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run(root / 'continuous', 2)
            run(root / 'interrupted', 1)
            run(root / 'interrupted', 2, resume=True)
            first = torch.load(root / 'continuous/checkpoints/last_model.pth',
                               map_location='cpu', weights_only=False)
            second = torch.load(root / 'interrupted/checkpoints/last_model.pth',
                                map_location='cpu', weights_only=False)
            self.assertEqual(first['next_epoch'], 2)
            self.assertEqual(second['next_epoch'], 2)
            self.assertEqual(first['train_loss'], second['train_loss'])
            self.assertEqual(first['val_instance_avg_iou'], second['val_instance_avg_iou'])
            for name, value in first['model_state_dict'].items():
                self.assertTrue(torch.equal(value, second['model_state_dict'][name]), name)


if __name__ == '__main__':
    unittest.main()
