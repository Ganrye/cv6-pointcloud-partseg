"""Seed training and resume at completed epoch boundaries."""
import os
from pathlib import Path
import random

import numpy as np
import torch


def seed_training(seed, deterministic=False):
    if not 0 <= seed < 2**32:
        raise ValueError('seed must be between 0 and 2**32 - 1')
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id):
    """DataLoader sets the Torch seed; align Python/NumPy in each worker."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def capture_rng_state(loader_generator):
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'loader': loader_generator.get_state(),
    }


def restore_rng_state(state, loader_generator):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    loader_generator.set_state(state['loader'].cpu())
    if state['cuda'] is not None:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Resume requires the same number of visible CUDA devices')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def validate_resume(checkpoint, args, dataset, eval_sampling, split_policy):
    if checkpoint.get('resume_version') not in (1, 2) or 'rng_state' not in checkpoint:
        raise ValueError('Checkpoint has no complete resume state; start a new experiment')
    if checkpoint.get('selection_split') != 'val' or checkpoint.get('split_policy') != split_policy:
        raise ValueError('Resume requires the independent train/val/test protocol')
    if checkpoint.get('split_fingerprints') != dataset.split_summary['membership_sha256']:
        raise ValueError('Dataset split membership changed')
    if checkpoint.get('eval_sampling') != eval_sampling:
        raise ValueError('Evaluation sampling changed')
    # The target total epoch count may increase; training protocol must not change.
    frozen = ('model', 'normal', 'seed', 'eval_seed', 'npoint', 'batch_size',
              'optimizer', 'learning_rate', 'decay_rate', 'step_size', 'lr_decay',
              'num_workers', 'deterministic')
    previous = checkpoint['training_args']
    changed = [key for key in frozen if previous.get(key) != getattr(args, key)]
    if changed:
        raise ValueError('Resume settings differ: ' + ', '.join(changed))


class ResumableBatchSampler:
    """Store one epoch's index batches and the next batch (no prefetch for mid-epoch resume)."""
    def __init__(self, dataset, batch_size, generator):
        self.base = torch.utils.data.BatchSampler(
            torch.utils.data.RandomSampler(dataset, generator=generator), batch_size, drop_last=True)
        self.batches = None
        self.next_batch = 0

    def __iter__(self):
        # This generator body runs after DataLoader consumes its worker-base seed.
        if self.batches is None:
            self.batches = list(self.base)
        while self.next_batch < len(self.batches):
            index = self.next_batch
            self.next_batch += 1
            yield self.batches[index]

    def __len__(self):
        return len(self.base)

    def reset_epoch(self):
        self.batches = None
        self.next_batch = 0

    def state_dict(self):
        return {'batches': self.batches, 'next_batch': self.next_batch}

    def load_state_dict(self, state):
        self.batches, self.next_batch = state['batches'], state['next_batch']
        if self.batches is None or not 0 <= self.next_batch <= len(self.batches):
            raise ValueError('Invalid saved batch cursor')
