"""Paired activation ablation on the frozen XYZ/B dispute cache (train and val only)."""
import csv
import hashlib
import json
import sys
from functools import partial
from itertools import combinations
from pathlib import Path

OUT = Path(__file__).resolve().parent
CACHE = OUT.parents[1] / 'log/part_seg/xyz_gate_pointnext_20261201'
sys.path.insert(0, str(CACHE))
import gate
import numpy as np
import torch
from torch.nn import functional as F

SEEDS = (493, 494, 495)
EPOCHS = 10
CUT = 0.20
METRICS = ('instance', 'category', 'small')
ACTIVATIONS = {
    'SiLU': torch.nn.SiLU,
    'ReLU': torch.nn.ReLU,
    'GELU': partial(torch.nn.GELU, approximate='none'),
    'LeakyReLU': partial(torch.nn.LeakyReLU, negative_slope=0.01),
}


def fit(x, y, u, seed, activation):
    gate.setseed(seed)
    model = gate.Arbiter(40, 'mlp')
    for layer in (1, 3):
        assert isinstance(model.net[layer], torch.nn.SiLU)
        model.net[layer] = ACTIVATIONS[activation]()
    init = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    model.cuda()
    ids = np.arange(len(x))
    index = torch.from_numpy(ids).cuda()
    model.mu.copy_(x[index].mean(0))
    model.sd.copy_(x[index].std(0).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    for epoch in range(1, EPOCHS + 1):
        order = torch.from_numpy(np.random.default_rng(501 + epoch).permutation(ids)).cuda()
        for batch in order.split(2048):
            optimizer.zero_grad(set_to_none=True)
            z = model(x[batch])
            loss = F.cross_entropy(z[:, :3], y[batch]) + .15 * F.smooth_l1_loss(z[:, 3], u[batch])
            loss.backward()
            optimizer.step()
    return model.eval(), init


def main():
    protocol = gate.get('protocol.json')
    assert gate.get('gate_config.json')['cut'] == CUT and gate.get('fits.json')['mlp']['epochs'] == EPOCHS
    meta = json.loads((gate.CACHE / 'val/objects.json').read_text(encoding='utf8'))
    train_meta = json.loads((gate.CACHE / 'train/objects.json').read_text(encoding='utf8'))
    assert len(train_meta['objects']) == 12105 and len(meta['objects']) == 1867
    assert not {r[0] for r in train_meta['objects']}.intersection(r[0] for r in meta['objects'])
    for group in ('tune', 'review'):
        assert [meta['objects'][i][0] for i in protocol[group]] == protocol[group + '_ids']
    raw = {k: np.load(gate.CACHE / f'val/{k}.npy') for k in ('y', 'c')}
    val = {p.stem: np.load(p) for p in (CACHE / 'val').glob('*.npy')}
    train = [torch.from_numpy(np.load(CACHE / f'train/{k}.npy')).cuda()
             for k in ('features', 'targets', 'util')]
    assert train[0].shape == (1154892, 40) and val['features'].shape == (179347, 40)
    features = torch.from_numpy(val['features']).cuda()
    ids = range(len(meta['objects']))
    results, rows_by_activation = [], {name: [] for name in ACTIVATIONS}
    for seed in SEEDS:
        seed_init = None
        for activation in rows_by_activation:
            model, init = fit(*train, seed, activation)
            if seed_init is None:
                seed_init = init
            assert seed_init == init
            with torch.no_grad():
                scores = torch.cat([gate.score(model, f, 'mlp') for f in features.split(65536)]).cpu().numpy()
            rows = gate.evaluate(raw, val, meta, ids, {'mlp': scores}, 'mlp', CUT)
            rows_by_activation[activation].append(rows)
            for group, subset in [('all', ids), ('review', protocol['review'])]:
                metrics = gate.stat([rows[i] for i in subset])
                results.append(dict(seed=seed, activation=activation, split=group, init_sha256=init,
                                    **{k: float(metrics[k]) for k in METRICS}, accepted=metrics['accepted']))
                print(seed, activation, group, *(round(metrics[k], 5) for k in METRICS), flush=True)
    with (OUT / 'results.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    summary = dict(seeds=SEEDS, threshold=CUT, epochs=EPOCHS, torch=torch.__version__,
                   activations={k: str(v()) for k, v in ACTIVATIONS.items()},
                   device=torch.cuda.get_device_name(), weights=protocol['weights'])
    for split, subset in [('all', ids), ('review', protocol['review'])]:
        stats = {}
        averages = {}
        for name, runs in rows_by_activation.items():
            values = np.asarray([[r[k] for k in METRICS] for r in results
                                 if r['split'] == split and r['activation'] == name])
            stats[name] = {k: dict(mean=float(v.mean()), sd=float(v.std(ddof=1))) for k, v in zip(METRICS, values.T)}
            averages[name] = [dict(runs[0][i], iou=np.mean([r[i]['iou'] for r in runs])) for i in subset]
        stats['paired_differences_pp'] = {}
        for a, b in combinations(ACTIVATIONS, 2):
            diff = {k: stats[a][k]['mean'] - stats[b][k]['mean'] for k in METRICS}
            diff['instance_ci95'] = gate.ci_pair(averages[a], averages[b])
            stats['paired_differences_pp'][f'{a} - {b}'] = diff
        summary[split] = stats
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
