"""Shared metric computation for validation, testing and prediction exports."""
from collections import defaultdict
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from data_utils import provider


@contextmanager
def b_inference_precision():
    # B's frozen features and confidence comparisons were validated in deterministic FP32.
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        if workspace is None:
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)


def one_hot(labels, device):
    return F.one_hot(labels.reshape(-1).long(), 16).float().to(device)


class SegmentationMetrics:
    def __init__(self, dataset):
        self.categories = dataset.seg_classes
        self.class_names = {index: cat for cat, index in dataset.classes.items()}
        self.shape_ious = defaultdict(list)
        self.seen = np.zeros(50, dtype=np.int64)
        self.correct = np.zeros(50, dtype=np.int64)
        self.total = self.right = 0
        self.shapes = []
        self.confusion = np.zeros((50, 50), dtype=np.int64)
        self.part_rows = []

    def update(self, logits, truth, labels, object_ids):
        predictions = []
        for scores, target, label, identity in zip(logits, truth, labels, object_ids):
            category = self.class_names[int(label)]
            parts = self.categories[category]
            if not np.isin(target, parts).all():
                raise ValueError(f'{identity}: GT contains illegal parts for {category}')
            prediction = np.asarray(parts)[scores[:, parts].argmax(axis=1)]
            match = prediction == target
            self.confusion += np.bincount(target * 50 + prediction, minlength=2500).reshape(50, 50)
            ious = []
            for part in parts:
                intersection = np.sum((prediction == part) & (target == part))
                union = np.sum((prediction == part) | (target == part))
                ious.append(float(intersection / union) if union else 1.0)
                self.part_rows.append({'object_id': identity, 'category': category, 'part': part,
                                       'intersection': int(intersection), 'union': int(union),
                                       'gt_points': int(np.sum(target == part)),
                                       'pred_points': int(np.sum(prediction == part)), 'iou': ious[-1]})
            shape_iou = float(np.mean(ious))
            self.shape_ious[category].append(shape_iou)
            self.total += len(target)
            self.right += int(match.sum())
            self.seen += np.bincount(target, minlength=50)
            self.correct += np.bincount(target[match], minlength=50)
            self.shapes.append({'object_id': identity, 'category': category, 'points': len(target),
                                'accuracy': float(match.mean()), 'iou': shape_iou})
            predictions.append(prediction)
        return predictions

    def summary(self):
        if not self.total:
            raise ValueError('Cannot evaluate an empty dataset')
        categories = {cat: {'count': len(self.shape_ious[cat]),
                            'iou': float(np.mean(self.shape_ious[cat])) if self.shape_ious[cat] else None}
                      for cat in self.categories}
        observed = self.seen > 0
        summary = {'accuracy': self.right / self.total,
                   'class_accuracy': float(np.mean(self.correct[observed] / self.seen[observed])),
                   'class_miou': float(np.mean([v['iou'] for v in categories.values() if v['count']])),
                   'instance_miou': float(np.mean([row['iou'] for row in self.shapes])),
                   'objects': len(self.shapes), 'points': self.total}
        return summary, categories


def train_epoch(model, criterion, optimizer, loader, device, progress=None, on_batch_end=None):
    model.train()
    saved = progress or {}
    loss_sum = saved.get('loss_sum', 0.0)
    nll_sum = saved.get('nll_sum', 0.0)
    right, total, objects = (saved.get(name, 0) for name in ('right', 'total', 'objects'))
    prior_seconds = saved.get('seconds', 0.0)
    started = time.perf_counter()
    sampler = loader.batch_sampler
    initial = sampler.next_batch if hasattr(sampler, 'next_batch') else 0
    # Reconstructing a DataLoader iterator must not consume a second worker-base seed.
    generator_state = loader.generator.get_state() if progress is not None else None
    iterator = iter(loader)
    if generator_state is not None:
        loader.generator.set_state(generator_state)
    for points, labels, target in tqdm(iterator, desc='train', total=len(loader), initial=initial, smoothing=0.9):
        points = points.numpy()
        points[:, :, :3] = provider.random_scale_point_cloud(points[:, :, :3])
        points[:, :, :3] = provider.shift_point_cloud(points[:, :, :3])
        points = torch.from_numpy(points).float().to(device).transpose(2, 1)
        labels, target = labels.to(device), target.long().to(device).reshape(-1)
        optimizer.zero_grad(set_to_none=True)
        scores, features = model(points, one_hot(labels, device))
        scores = scores.reshape(-1, 50)
        loss = criterion(scores, target, features)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        optimizer.step()
        count = target.numel()
        loss_sum += loss.item() * count
        nll_sum += F.nll_loss(scores.detach(), target).item() * count
        right += int((scores.argmax(1) == target).sum().item())
        total += count
        objects += points.shape[0]
        current = dict(loss_sum=loss_sum, nll_sum=nll_sum, right=right, total=total,
                       objects=objects, seconds=prior_seconds + time.perf_counter() - started)
        if on_batch_end is not None and on_batch_end(current):
            return {'paused': True, 'progress': current}
    if not total:
        raise ValueError('No training batches; reduce --batch_size or check the dataset')
    return {'loss': loss_sum / total, 'nll_loss': nll_sum / total, 'accuracy': right / total,
            'objects': objects, 'points': total, 'seconds': prior_seconds + time.perf_counter() - started}

def evaluate(model, criterion, loader, device, seed, num_votes=1, vis_samples=0, analysis=False,
             prediction_dir=None):
    dataset = loader.dataset
    grouped = defaultdict(list)
    for index, (category, _) in enumerate(dataset.datapath):
        grouped[category].append(index)
    # Selection precedes inference and is independent of prediction quality.
    order = [grouped[cat][depth] for depth in range(max(map(len, grouped.values()), default=0))
             for cat in grouped if depth < len(grouped[cat])]
    selected = set(order[:vis_samples])
    metrics = SegmentationMetrics(dataset)
    samples = []
    prediction_records = []
    if prediction_dir is not None:
        prediction_dir = Path(prediction_dir)
        prediction_dir.mkdir(parents=True, exist_ok=True)
    total_loss = total_nll = total_points = offset = 0
    started = time.perf_counter()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    model.eval()
    with tempfile.TemporaryDirectory(prefix='partseg_analysis_') as cache, torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(seed)
        for points, labels, target, *extra in tqdm(loader, desc=dataset.split, smoothing=0.9):
            # Fusion uses the source index to collapse repeated samples. Never pass targets.
            model_inputs = [source.to(device) for source in extra]
            xyz = points[:, :, :3].numpy().copy()
            labels_numpy, truth = labels.reshape(-1).numpy(), target.numpy()
            inputs, targets = points.float().to(device).transpose(2, 1), target.long().to(device)
            scores = None
            for _ in range(num_votes):
                output, features = model(inputs, one_hot(labels, device), *model_inputs)
                scores = output if scores is None else scores + output
            scores = scores / num_votes
            flat, flat_targets = scores.reshape(-1, 50), targets.reshape(-1)
            loss = criterion(flat, flat_targets, features)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite evaluation loss')
            count = flat_targets.numel()
            total_loss += loss.item() * count
            total_nll += F.nll_loss(flat, flat_targets).item() * count
            total_points += count
            identities = [dataset.object_id(dataset.datapath[i][1]) for i in range(offset, offset + len(points))]
            predictions = metrics.update(scores.cpu().numpy(), truth, labels_numpy, identities)
            for local, prediction in enumerate(predictions):
                if prediction_dir is not None:
                    name = f'{offset + local:06d}.npz'
                    np.savez_compressed(prediction_dir / name, points=xyz[local], truth=truth[local],
                                        prediction=prediction)
                    prediction_records.append({'object_id': identities[local],
                                               'category': metrics.shapes[-len(points) + local]['category'],
                                               'file': name})
                if analysis and vis_samples:
                    np.savez_compressed(Path(cache) / f'{offset + local}.npz', points=xyz[local],
                                        truth=truth[local], prediction=prediction)
                if offset + local in selected:
                    row = metrics.shapes[-len(points) + local]
                    samples.append({**row, 'parts': dataset.seg_classes[row['category']],
                                    'points': xyz[local], 'truth': truth[local].copy(),
                                    'prediction': prediction.copy()})
            offset += len(points)
        if analysis and vis_samples:
            # Read selected arrays from disk instead of retaining all test clouds in RAM.
            for category in sorted(grouped):
                ranked = sorted((i for i, row in enumerate(metrics.shapes) if row['category'] == category),
                                key=lambda i: (metrics.shapes[i]['iou'], metrics.shapes[i]['object_id']))
                for role, index in [('worst', ranked[0]), ('median', ranked[(len(ranked)-1)//2])]:
                    row = metrics.shapes[index]
                    with np.load(Path(cache) / f'{index}.npz') as arrays:
                        samples.append({**row, 'selection': role, 'parts': dataset.seg_classes[category],
                                        **{key: arrays[key].copy() for key in ('points', 'truth', 'prediction')}})
    summary, categories = metrics.summary()
    summary.update(loss=total_loss / total_points, nll_loss=total_nll / total_points,
                   seconds=time.perf_counter() - started, num_votes=num_votes)
    if analysis:
        summary['analysis'] = {'confusion': metrics.confusion.tolist(), 'per_shape_parts': metrics.part_rows}
    if prediction_dir is not None:
        with (prediction_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['object_id', 'category', 'file'])
            writer.writeheader()
            writer.writerows(prediction_records)
    return summary, categories, metrics.shapes, samples
