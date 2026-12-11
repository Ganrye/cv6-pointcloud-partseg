"""Checks for exact completed-batch continuation, including the real GPU training entry."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import train_partseg
from data_utils.ShapeNetDataLoader import PartNormalDataset
from partseg.training_state import ResumableBatchSampler

DATA = train_partseg.ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'


class BatchOrderTests(unittest.TestCase):
    def test_sampler_keeps_the_previous_epoch_order_and_generator_state(self):
        dataset = TensorDataset(torch.arange(23))
        old_generator = torch.Generator().manual_seed(42)
        old_loader = DataLoader(dataset, batch_size=4, shuffle=True, drop_last=True,
                                generator=old_generator)
        expected = [batch[0].tolist() for batch in old_loader]
        new_generator = torch.Generator().manual_seed(42)
        new_sampler = ResumableBatchSampler(dataset, 4, new_generator)
        new_loader = DataLoader(dataset, batch_sampler=new_sampler, generator=new_generator)
        actual = [batch[0].tolist() for batch in new_loader]
        self.assertEqual(expected, actual)
        self.assertTrue(torch.equal(old_generator.get_state(), new_generator.get_state()))


@unittest.skipUnless(torch.cuda.is_available() and DATA.is_dir(), 'requires CUDA and ShapeNetPart')
class GPUBatchResumeTests(unittest.TestCase):
    def test_pause_after_first_batch_matches_uninterrupted_second_epoch(self):
        def tiny_dataset(*args, **kwargs):
            data = PartNormalDataset(*args, **kwargs)
            data.datapath = data.datapath[:12]
            return data

        def run(directory, pause_file=None, resume=False):
            argv = ['--log_dir', str(directory), '--epoch', '2', '--batch_size', '4',
                    '--npoint', '128', '--seed', '17', '--num_workers', '0', '--deterministic',
                    '--checkpoint_steps', '1']
            if pause_file:
                argv.extend(['--pause_file', str(pause_file)])
            if resume:
                argv.append('--resume')
            with patch.object(train_partseg, 'PartNormalDataset', side_effect=tiny_dataset):
                return train_partseg.main(train_partseg.parse_args(argv))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIsNone(run(root / 'continuous'))
            pause = root / 'PAUSE'
            pause.touch()
            self.assertEqual(run(root / 'interrupted', pause), 75)
            path = root / 'interrupted/checkpoints/last_model.pth'
            interrupted = torch.load(path, map_location='cpu', weights_only=False)
            self.assertEqual(interrupted['next_epoch'], 0)
            self.assertEqual(interrupted['train_batch_state']['next_batch'], 1)
            self.assertEqual(interrupted['train_progress']['objects'], 4)
            pause.unlink()
            self.assertIsNone(run(root / 'interrupted', pause, resume=True))
            first = torch.load(root / 'continuous/checkpoints/last_model.pth', map_location='cpu', weights_only=False)
            second = torch.load(path, map_location='cpu', weights_only=False)
            self.assertEqual(first['next_epoch'], 2)
            self.assertEqual(second['next_epoch'], 2)
            self.assertEqual(first['train_loss'], second['train_loss'])
            self.assertEqual(first['val_instance_avg_iou'], second['val_instance_avg_iou'])
            for name, value in first['model_state_dict'].items():
                self.assertTrue(torch.equal(value, second['model_state_dict'][name]), name)


if __name__ == '__main__':
    unittest.main()
