"""Bounded real-input training-step probe; never reported as evaluation accuracy."""
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'models')]
from data_utils.ShapeNetDataLoader import PartNormalDataset
from partseg.partseg_engine import one_hot
from pointnet_part_seg import get_model, get_loss
from partseg.training_state import seed_training


def main():
    device = torch.device('cuda')
    torch.set_num_threads(8)
    seed_training(42)
    dataset = PartNormalDataset(root=ROOT / 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
                                split='train', npoints=2048)
    rows = []
    for batch in (4, 8, 16):
        seed_training(42)
        model, criterion = get_model(50, normal_channel=False).to(device), get_loss().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        points, labels, target = next(iter(torch.utils.data.DataLoader(dataset, batch_size=batch)))
        points = points.to(device).transpose(2, 1)
        labels, target = one_hot(labels, device), target.long().to(device).reshape(-1)
        times = []
        torch.cuda.reset_peak_memory_stats()
        for step in range(8):
            torch.cuda.synchronize()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            scores, features = model(points, labels)
            loss = criterion(scores.reshape(-1, 50), target, features)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 3:
                times.append(time.perf_counter() - started)
        row = {'batch_size': batch, 'points': 2048, 'input': 'XYZ',
               'mean_step_seconds': sum(times) / len(times),
               'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
               'scope': 'same real training batch, 3 warmup + 5 timed steps; excludes IO/val/logging'}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del model, criterion, optimizer, points, labels, target, scores, features, loss
        torch.cuda.empty_cache()
    out = ROOT / 'log/p2_preflight/gpu_probe.json'
    out.write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
