import copy
from pathlib import Path
import random
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from partseg.training_state import (seed_training, capture_rng_state, restore_rng_state,
                            atomic_save, validate_resume)


class TrainingStateTests(unittest.TestCase):
    def test_interrupted_adam_training_matches_continuous_training(self):
        """Exercise real optimizer, dropout, shuffle and Python/NumPy randomness."""
        seed_training(17)
        inputs = torch.arange(48, dtype=torch.float32).reshape(12, 4) / 48
        labels = torch.arange(12) % 2
        generator = torch.Generator().manual_seed(17)
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=4,
                            shuffle=True, generator=generator)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.2),
                                    torch.nn.Linear(8, 2))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        def epoch():
            losses = []
            for x, y in loader:
                noise = torch.from_numpy(np.random.normal(0, 0.01, x.shape).astype('float32'))
                x = x + noise + random.random() * 0.001
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            return losses

        epoch()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            atomic_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'rng': capture_rng_state(generator), 'next_epoch': 1}, path)
            continuous_losses = epoch()
            continuous_weights = copy.deepcopy(model.state_dict())
            # Reconstruct process-like initialization, then load persisted state.
            seed_training(999)
            model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.2),
                                        torch.nn.Linear(8, 2))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            restore_rng_state(checkpoint['rng'], generator)
            resumed_losses = epoch()
        self.assertEqual(continuous_losses, resumed_losses)
        for name, expected in continuous_weights.items():
            self.assertTrue(torch.equal(expected, model.state_dict()[name]), name)

    def test_resume_rejects_changed_training_conditions(self):
        from train_partseg import parse_args
        args = parse_args(['--num_workers', '0'])
        dataset = SimpleNamespace(split_summary={'membership_sha256': {'train': 'a'}})
        checkpoint = {'resume_version': 1, 'rng_state': {}, 'selection_split': 'val',
                      'split_policy': 'policy', 'training_args': vars(args).copy(),
                      'split_fingerprints': {'train': 'a'}, 'eval_sampling': {'seed': 42}}
        validate_resume(checkpoint, args, dataset, {'seed': 42}, 'policy')
        args.batch_size += 1
        with self.assertRaisesRegex(ValueError, 'batch_size'):
            validate_resume(checkpoint, args, dataset, {'seed': 42}, 'policy')

    def test_existing_experiment_requires_explicit_resume(self):
        from train_partseg import main, parse_args
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'checkpoints').mkdir()
            (path / 'checkpoints' / 'best_model.pth').write_bytes(b'existing')
            with self.assertRaises(FileExistsError):
                main(parse_args(['--log_dir', str(path)]))
            with self.assertRaisesRegex(ValueError, 'last_model'):
                main(parse_args(['--log_dir', str(path), '--resume']))


if __name__ == '__main__':
    unittest.main()
