"""Verify the nested input samples using hashes and rescore only identical 512 targets."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "directory", type=Path, help="Working directory containing tables/ or raw/ and protocol.json"
)

parser.add_argument(
    "--data", type=Path, help="Original ShapeNetPart directory, for coordinate/normal verification"
)
parser.add_argument("--source", type=Path, help="Root of the archived P2 implementation")
opts = parser.parse_args()
if bool(opts.data) != bool(opts.source):
    parser.error("--data and --source must be supplied together")
here = opts.directory.resolve()
raw = here / "raw"
(here / "tables").mkdir(exist_ok=True)
parts = json.loads((here / "protocol.json").read_text(encoding="utf8"))["parts"]
with np.load(raw / "objects.npz") as f:
    ids, cats = f["ids"], f["categories"]
assert len(set(ids)) == len(ids) == 2874 and set(cats) == set(parts)
ds = None
if opts.data:
    sys.path.insert(0, str(opts.source.resolve()))
    from data_utils.ShapeNetDataLoader import PartNormalDataset

    ds = PartNormalDataset(
        root=opts.data, npoints=2048, split="test", normal_channel=True, eval_seed=42
    )
    assert list(ids) == [ds.object_id(p) for _, p in ds.datapath] and parts == ds.seg_classes
rows = []
for seed in range(42, 47):
    ns = (512, 1024, 2048)
    with np.load(raw / f"n2048_s{seed}.npz") as f:
        alltruth = f["truth"]
    assert alltruth.shape == (2874, 2048)
    if ds is not None:
        ds.eval_seed = seed
        h = {n: hashlib.sha256() for n in ns}
        for i in range(len(ds)):
            xyz, _, y = ds[i]
            assert np.array_equal(alltruth[i], y)
            for n in ns:
                h[n].update(xyz[:n].tobytes())
    for n in ns:
        tag = f"n{n}_s{seed}"
        if ds is not None:
            assert (
                h[n].hexdigest()
                == json.loads((raw / (tag + ".json")).read_text(encoding="utf8"))["input_sha256"]
            )
        with np.load(raw / (tag + ".npz")) as f:
            assert np.array_equal(alltruth[:, :n], f["truth"])
            gt = alltruth[:, :512]
            for k in ("xyz", "normal", "invT"):
                pred = f[k][:, :512]
                shape = []
                cls = []
                sm = []
                for cat, labels in parts.items():
                    ix = cats == cat
                    g = gt[ix]
                    pr = pred[ix]
                    scores = []
                    for lab in labels:
                        t = g == lab
                        p = pr == lab
                        u = (t | p).sum(1)
                        hits = (t & p).sum(1)
                        iou = np.divide(hits, u, out=np.ones(len(g)), where=u > 0)
                        scores.append(iou)
                        small = (t.sum(1) > 0) & (t.sum(1) <= 25)
                        sm.extend(iou[small])
                    per = np.mean(scores, axis=0)
                    cls.append(np.mean(per))
                    shape.extend(per)
                rows.append(
                    dict(
                        n=n,
                        seed=seed,
                        model=k,
                        fixed_points=512,
                        instance_miou=100 * np.mean(shape),
                        class_miou=100 * np.mean(cls),
                        accuracy=100 * np.mean(gt == pred),
                        small_iou=100 * np.mean(sm),
                        small_count=len(sm),
                    )
                )
    print(
        "Truth prefixes and input hashes verified"
        if ds is not None
        else "Truth prefixes verified (without coordinates)",
        seed,
    )
with (here / "tables/common_points.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for k in ["xyz", "normal", "invT"]:
    for n in ns:
        print(
            k,
            n,
            [
                round(float(np.mean([r[m] for r in rows if r["n"] == n and r["model"] == k])), 4)
                for m in ("instance_miou", "class_miou", "accuracy", "small_iou")
            ],
        )
