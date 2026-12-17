"""Train disagreement gates on cached XYZ/B predictions. No test data required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = ROOT / "log/part_seg"
BASE = LOG / "xyz_gate_pointnext_20261201"
DATA = LOG / "pointplus/cache"
OUT = HERE / "cache"
OUT.mkdir(exist_ok=True)
CUTS = [0., .05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .55, .60]
SEEDS = (493, 494, 495)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Split:
    def __init__(self, split):
        assert split in ("train", "val")
        self.split = split
        self.meta = read(DATA / split / "objects.json")
        self.ids = [r[0] for r in self.meta["objects"]]
        self.cat = np.load(DATA / split / "c.npy").reshape(-1).astype(int)
        self.n = len(self.cat)
        self.parts = np.array([len(p) for p in self.meta["parts"]])[self.cat]
        for key in ("features", "targets", "objects", "first", "idx", "lab", "util"):
            setattr(self, key, np.load(BASE / split / (key + ".npy")))
        ii, jj = np.nonzero(np.take_along_axis(self.first, self.idx, 1) != self.lab)
        assert np.array_equal(ii, self.objects) and self.features.shape == (len(ii), 40)
        self.point = self.idx[ii, jj]
        self.a = self.first[ii, self.point]
        self.b = self.lab[ii, jj]
        assert self.first.shape == (self.n, 2048) and self.lab.shape == (self.n, 409)
        assert len(self.ids) == len(set(self.ids)) == self.n

    def inputs(self, kind, device="cuda"):
        x = torch.from_numpy(self.features).to(device)
        if kind.endswith("labels"):
            x = torch.cat([x, F.one_hot(torch.as_tensor(self.a, device=device).long(), 50),
                           F.one_hot(torch.as_tensor(self.b, device=device).long(), 50)], 1)
        if "context" in kind:
            from context import cached_context
            x = torch.cat([x, cached_context(self, OUT, DATA).to(device)], 1)
        if "ssg" in kind:
            x = torch.cat([x, torch.as_tensor(self.ssg_features(), device=device)], 1)
        return x

    def ssg_features(self):
        # SSG's 409 slots generally differ from XYZ's. Join by original point index.
        root = DATA.parent
        path = root / "head_cache" / self.split
        lock = read(root / "backbone_lock.json")["chosen"]
        assert lock["sha"] == sha(root / "ssg256/best.pt")
        assert read(path / "done.json") == dict(version="ssg256", weights=lock["sha"], n=self.n)
        prob = np.load(path / "p.npy", mmap_mode="r")
        slots = np.full_like(self.first, -1, dtype=np.int16)
        slots[np.arange(self.n)[:, None], np.load(path / "idx.npy")] = np.arange(409)
        slot = slots[self.objects, self.point]
        hard = np.load(path / "first.npy")[self.objects, self.point]
        valid = slot >= 0
        pa = (hard == self.a).astype(np.float32)
        pb = (hard == self.b).astype(np.float32)
        for p, label in [(pa, self.a), (pb, self.b)]:
            p[valid] = prob[self.objects[valid], slot[valid], label[valid]]
        return np.column_stack([valid, pa, pb, pb - pa, hard == self.a, hard == self.b]).astype(np.float32)


class Evaluation:
    """Exact legal-part IoUs via sparse TP/union changes on the selected objects."""
    def __init__(self, val, ids):
        self.ids = np.asarray(ids)
        self.c = val.cat[self.ids]
        self.parts = val.parts[self.ids]
        self.counts = np.bincount(self.c, minlength=16)
        assert (self.counts > 0).all()
        first = val.first[self.ids]
        y = np.load(DATA / "val/y.npy", mmap_mode="r")[self.ids]
        offset = np.arange(len(ids)) * 50
        size = len(ids) * 50
        pos = np.full(val.n, -1)
        pos[self.ids] = np.arange(len(ids))
        self.mask = pos[val.objects] >= 0
        i = pos[val.objects[self.mask]]
        gt = y[i, val.point[self.mask]]
        self.a = offset[i] + val.a[self.mask]
        self.b = offset[i] + val.b[self.mask]
        self.ok_a = val.a[self.mask] == gt
        self.ok_b = val.b[self.mask] == gt
        self.gt = np.bincount((offset[:, None] + y).ravel(), minlength=size)
        pred = (offset[:, None] + first).ravel()
        self.tp = np.bincount(pred[(y == first).ravel()], minlength=size)
        self.union = np.bincount(pred, minlength=size) + self.gt - self.tp
        self.little = (self.gt > 0) & (self.gt <= 102)

    def result(self, accept):
        def count(indices, mask):
            return np.bincount(indices[accept & mask], minlength=len(self.gt))
        tp = self.tp - count(self.a, self.ok_a) + count(self.b, self.ok_b)
        union = self.union - count(self.a, ~self.ok_a) + count(self.b, ~self.ok_b)
        iou = np.divide(tp, union, out=np.ones(len(tp)), where=union > 0)
        obj = 100 * (1 - (1 - iou).reshape(-1, 50).sum(1) / self.parts)
        cat = np.bincount(self.c, weights=obj) / self.counts
        return dict(instance=float(obj.mean()), category=float(cat.mean()),
                    small=float(100 * iou[self.little].mean()), accepted=int(accept.sum())), obj


class Gate(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        hidden = (128, 64, 32) if "wide" in kind else (64, 32)
        act = nn.GELU if kind == "gelu" else nn.SiLU
        layers = []
        for h in hidden:
            if kind.startswith("glu"):
                layers.extend([nn.Linear(width, 2 * h), nn.GLU()])
            else:
                layers.extend([nn.Linear(width, h), act()])
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, 4))

    def forward(self, x):
        return self.net(((x - self.mu) / self.sd).clamp(-10, 10))


def original():
    assert sha(BASE / "mlp.pt") == read(BASE / "fits.json")["mlp"]["sha"]
    model = Gate(40, "base")
    model.load_state_dict(torch.load(BASE / "mlp.pt", map_location="cpu", weights_only=True))
    return model.eval()


def margin(z):
    p = z[..., :3].softmax(-1)
    return p[..., 1] - p[..., 0]


@torch.no_grad()
def scores(model, x):
    z = torch.cat([model(t) for t in x.split(65536)])
    return margin(z).cpu().numpy(), z[:, 3].cpu().numpy()


def fit(train, x, kind, seed):
    torch.manual_seed(seed)
    fine = kind in ("continue", "weighted")
    model = (original() if fine else Gate(x.shape[1], kind)).cuda()
    y = torch.as_tensor(train.targets, device="cuda")
    u = torch.as_tensor(train.util, device="cuda")
    if not fine:
        model.mu.copy_(x.mean(0))
        model.sd.copy_(x.std(0).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003 if fine else .002, weight_decay=.0005)
    if kind == "weighted":
        weight = (1 + u.abs()).sqrt()
        weight /= weight.mean()
    model.train()
    for ep in range(1, (5 if fine else 10) + 1):
        order = torch.from_numpy(np.random.default_rng(501 + ep + (seed if fine else 0)).permutation(len(x))).cuda()
        for batch in order.split(2048):
            z = model(x[batch])
            ce = F.cross_entropy(z[:, :3], y[batch], reduction="none")
            if kind == "weighted":
                ce = ce * weight[batch]
            loss = ce.mean() + .15 * F.smooth_l1_loss(z[:, 3], u[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def splits():
    train, val = Split("train"), Split("val")
    protocol = read(BASE / "protocol.json")
    assert len(train.ids) == 12105 and len(val.ids) == 1867
    assert not set(train.ids).intersection(val.ids)
    assert sorted(protocol["tune"] + protocol["review"]) == list(range(val.n))
    for part in ("tune", "review"):
        assert [val.ids[i] for i in protocol[part]] == protocol[part + "_ids"]
    return train, val, protocol


def sweep(ev, pred):
    return [dict(cut=c, **ev.result(pred[ev.mask] > c)[0]) for c in CUTS]


def run(kinds, seeds):
    setup()
    train, val, protocol = splits()
    tune = Evaluation(val, protocol["tune"])
    pred, utility = scores(original().cuda(), val.inputs("base"))
    ref = tune.result(pred[tune.mask] > .2)[0]
    assert abs(ref["instance"] - read(BASE / "gate_validation.json")["groups"]["tune"]["selected"]["instance"]) < 1e-7
    print("reference", ref, flush=True)

    def record(name, score):
        grid = sweep(tune, score)
        (OUT / (name + ".json")).write_text(json.dumps(grid, indent=2))
        best = max(grid, key=lambda r: r["instance"])
        print(name, "fixed", round(grid[4]["instance"], 5), "best", best, flush=True)
    record("base", pred)
    record("blend", .75 * pred + .25 * np.tanh(utility))
    for kind in kinds:
        x = train.inputs(kind)
        valid = val.inputs(kind)
        for seed in seeds:
            start = time.perf_counter()
            name = f"{kind}_{seed}"
            model = fit(train, x, kind, seed)
            torch.save(model.cpu().state_dict(), OUT / (name + ".pt"))
            score, _ = scores(model.cuda(), valid)
            record(name, score)
            print("seconds", round(time.perf_counter() - start, 1), flush=True)
        del x, valid
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", nargs="+", choices=("continue", "weighted", "wide", "labels", "context", "context_labels", "wide_labels", "glu", "glu_labels", "gelu", "silu", "ssg", "ssg_context_labels"),
                        default=["continue", "weighted", "wide", "labels", "context"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[493])
    args = parser.parse_args()
    run(args.kinds, args.seeds)
