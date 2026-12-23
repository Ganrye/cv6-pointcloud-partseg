"""Recalculate metrics from integer predictions independently of the repository meter."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "directory", type=Path, help="Working directory containing tables/ or raw/ and protocol.json"
)

parser.add_argument(
    "--partial", action="store_true", help="Inspect completed jobs without writing tables"
)
opts = parser.parse_args()


home = opts.directory.resolve()
raw = home / "raw"
out = home / "tables"
out.mkdir(exist_ok=True)
proto = json.loads((home / "protocol.json").read_text(encoding="utf8"))
classes = proto["parts"]
with np.load(raw / "objects.npz") as f:
    ids, cats = f["ids"], f["categories"]
assert len(set(ids)) == 2874 and set(cats) == set(classes)


def write(name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


keys = ["xyz", "normal", "invT"]
pairs = [("normal", "xyz"), ("invT", "normal"), ("invT", "xyz")]
metrics = ["instance_miou", "class_miou", "accuracy", "small_iou"]
ns = [512, 1024, 2048]
seeds = list(range(42, 47))
rows = []
category_rows = []
object_rows = []
summ = []
pair_rows = []
deltas = []
audit = []
stems = list(raw.glob("n*_s*.json"))
partial = opts.partial
if not partial:
    assert len(stems) == 15
for s in seeds:
    common = []
    small_details = {}
    full = None
    for n in reversed(ns):
        tag = f"n{n}_s{s}"
        jp = raw / (tag + ".json")
        if not jp.exists() and partial:
            continue
        j = json.loads(jp.read_text(encoding="utf8"))
        records = {r["model"]: r for r in j["records"]}
        assert set(records) == set(keys)
        with np.load(raw / (tag + ".npz")) as z:
            truth = z["truth"]
            preds = {k: z[k] for k in keys}
        assert truth.shape == (2874, n)
        if n == 2048:
            full = truth
        assert np.array_equal(truth, full[:, :n])
        # Categories have 2 to 6 parts. Build an independent shape-by-legal-part table.
        legal = np.array([classes[c] + [255] * (6 - len(classes[c])) for c in cats], dtype="uint8")
        valid = legal != 255

        def hist(y):
            offsets = (np.arange(len(y))[:, None] * 6).astype(np.int32)
            loc = y.astype(np.int32) - legal[:, :1].astype(np.int32)
            assert np.all(loc >= 0) and np.all(loc < valid.sum(1, keepdims=True))
            return offsets + loc

        def counts(idx):
            return np.bincount(idx.ravel(), minlength=6 * len(ids)).reshape(-1, 6)

        gind = hist(truth)
        gcount = counts(gind)
        small = (gcount > 0) & (20 * gcount <= n)
        common.append(small)
        shapem = {}
        for k in keys:
            r = records[k]
            assert (r["seed"], r["n"], r["objects"], r["points"]) == (s, n, 2874, 2874 * n)
            y = preds[k]
            assert y.shape == truth.shape
            pind = hist(y)
            pcount = counts(pind)
            match = truth == y
            tp = counts(gind[match])
            union = gcount + pcount - tp
            iou = np.divide(tp, union, out=np.ones_like(tp, dtype=float), where=(union != 0))
            obj = (iou * valid).sum(1) / valid.sum(1)
            shapem[k] = obj
            cls = {}
            for cat in sorted(classes):
                ix = cats == cat
                cls[cat] = obj[ix].mean()
                assert abs(cls[cat] - r["category"][cat]["iou"]) < 1e-10
                category_rows.append(
                    dict(
                        n=n,
                        seed=s,
                        model=k,
                        category=cat,
                        count=int(ix.sum()),
                        iou_pct=100 * cls[cat],
                    )
                )
            data = dict(
                instance_miou=obj.mean(),
                class_miou=float(np.mean(list(cls.values()))),
                accuracy=match.mean(),
                small_iou=iou[small].mean(),
            )
            for m in metrics[:3]:
                assert abs(data[m] - r[m]) < 1e-10, (tag, k, m)
            if n == 2048 and s == 42:
                assert small.sum() == 681
                if k != "xyz":
                    baseline = {"normal": 0.393067709014076, "invT": 0.39660700561452544}[k]
                    assert abs(data["small_iou"] - baseline) < 0.00005
            entry = dict(
                n=n,
                seed=s,
                model=k,
                objects=len(ids),
                **{m: 100 * v for m, v in data.items()},
                small_count=int(small.sum()),
                small_upper=n // 20,
                invT_fallback=r["fallback"],
            )
            rows.append(entry)
            small_details[n, k] = (entry, iou)
        object_rows.extend(
            dict(
                n=n,
                seed=s,
                object_id=ident,
                category=cats[i],
                **{k: 100 * shapem[k][i] for k in keys},
            )
            for i, ident in enumerate(ids)
        )
        audit.append(
            dict(
                n=n,
                seed=s,
                objects=len(ids),
                input_hash=j["input_sha256"],
                seconds=j["seconds"],
                small_count=int(small.sum()),
                absent=int(((gcount == 0) & valid).sum()),
            )
        )
        print(
            tag,
            small.sum(),
            [
                (
                    k,
                    round(small_details[n, k][0]["instance_miou"], 4),
                    round(small_details[n, k][0]["small_iou"], 4),
                )
                for k in keys
            ],
        )
    if common:
        cohort = np.logical_and.reduce(common)
        for (n, k), (row, iou) in small_details.items():
            row["matched_small_count"] = int(cohort.sum())
            row["matched_small_iou"] = 100 * iou[cohort].mean()
if partial:
    sys.exit()
assert len(set(r["input_hash"] for r in audit)) == 15
rows.sort(key=lambda r: (r["n"], r["seed"], keys.index(r["model"])))
write("runs45", rows)
write("categories", category_rows)
write("sampling", audit)
write("objects", object_rows)
by = {(r["n"], r["seed"], r["model"]): r for r in rows}
assert len(by) == 45


def stats(v):
    return dict(mean=np.mean(v), sd=np.std(v, ddof=1), minimum=np.min(v), maximum=np.max(v))


def vs(n, k, m):
    return np.array([by[n, s, k][m] for s in seeds])


for n in ns:
    for k in keys:
        data = dict(n=n, model=k)
        for m in [*metrics, "matched_small_iou"]:
            for stat, t in stats(vs(n, k, m)).items():
                data[m + "_" + stat] = t
        summ.append(data)
    for a, b in pairs:
        for m in [*metrics, "matched_small_iou"]:
            v = vs(n, a, m) - vs(n, b, m)
            pair_rows.append(
                dict(
                    n=n,
                    comparison=a + "-" + b,
                    metric=m,
                    **stats(v),
                    wins=int((v > 0).sum()),
                    **{f"seed_{s}": d for s, d in zip(seeds, v)},
                )
            )
for k in keys:
    for m in [*metrics, "matched_small_iou"]:
        v = vs(2048, k, m) - vs(512, k, m)
        deltas.append(
            dict(
                comparison="2048-512",
                model=k,
                metric=m,
                **stats(v),
                **{f"seed_{s}": d for s, d in zip(seeds, v)},
            )
        )
write("summary9", summ)
write("paired", pair_rows)
write("density", deltas)
print(
    "Verified",
    len(rows),
    "runs,",
    len(object_rows),
    "paired shape records. Seconds",
    sum(r["seconds"] for r in audit),
)
