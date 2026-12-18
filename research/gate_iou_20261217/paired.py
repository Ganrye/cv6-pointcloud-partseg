"""One paired test of the locked single gate against the existing deployment."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiment import BASE, DATA, HERE, LOG, OUT, read, setup, sha
from compare import load_gate
from verify import load_networks, predict

DEST = HERE / "paired"
OLD = LOG / "pointnet_xyz_b/evaluations/20261201T120018541375Z_232bca"
N = 2874


def store(name, rows):
    with (DEST / name).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def bootstrap(values, c):
    # Resample the same objects for both methods, within each category.
    rng = np.random.default_rng(31126)
    total = np.zeros((3000, 6))
    for k in range(16):
        data = values[c == k]
        for start in range(0, 3000, 100):
            block = data[rng.integers(len(data), size=(100, len(data)))].sum(axis=1)
            total[start:start+100, :5] += block
            total[start:start+100, 5] += block[:, 0] / (16 * len(data))
    fields = [total[:, 0]/len(c), total[:, 5], total[:, 1]/total[:, 2], total[:, 3]/total[:, 4]]
    return {k:np.percentile(100 * v, [2.5, 97.5]).tolist()
            for k,v in zip(("instance", "category", "small", "accuracy"),fields)}


def summarize(meta, c, y, prior, updated):
    per_object, per_part = [], []
    for i, (oid, name) in enumerate(meta["objects"]):
        assert meta["categories"][c[i]] == name
        parts = meta["parts"][c[i]]
        gt, a, b = y[i], prior[i], updated[i]
        assert np.isin(np.stack((gt, a, b)), parts).all()
        row = dict(id=oid, category=name)
        small = []
        scores = []
        for part in parts:
            truth = gt == part
            n = int(truth.sum())
            p = dict(id=oid, category=name, part=part, gt=n)
            iou = []
            for label, z in (("original", a), ("new", b)):
                found = z == part
                tp = int((truth & found).sum())
                union = int((truth | found).sum())
                p[label+"_points"] = int(found.sum())
                p[label+"_iou"] = tp / union if union else 1.
                iou.append(p[label+"_iou"])
            per_part.append(p)
            scores.append(iou)
            if 0 < n <= 102:
                small.append(iou)
        ia, ib = np.mean(scores, axis=0)
        sa, sb = np.sum(small, axis=0) if small else (0., 0.)
        row.update(old_iou=ia, new_iou=ib, delta_pp=100*(ib-ia),
                   small_n=len(small), small_old_sum=sa, small_new_sum=sb,
                   correct_old=int((a==gt).sum()), correct_new=int((b==gt).sum()),
                   changed=int((b!=a).sum()), fixed=int(((a!=gt)&(b==gt)).sum()),
                   harmed=int(((a==gt)&(b!=gt)).sum()))
        per_object.append(row)
    store("objects.csv", per_object)
    store("parts.csv", per_part)
    def group(name, rows):
        def s(field):
            return sum(r[field] for r in rows)
        n = len(rows)
        small_n = s("small_n")
        out = dict(category=name, objects=n, points=2048*n, small_n=small_n)
        for key, old, new, denominator in (
            ("instance", "old_iou", "new_iou", n),
            ("small", "small_old_sum", "small_new_sum", small_n),
            ("accuracy", "correct_old", "correct_new", 2048*n)):
            for field, v in [("old",s(old)),("new",s(new)),("delta",s(new)-s(old))]:
                out[key+"_"+field] = 100*v/denominator if denominator else None
        out.update(improved=sum(1 for r in rows if r["delta_pp"]>1e-9),
                   degraded=sum(1 for r in rows if r["delta_pp"]< -1e-9),
                   changed=s("changed"), fixed=s("fixed"), harmed=s("harmed"), net=s("fixed")-s("harmed"))
        out["equal"] = n - out["improved"] - out["degraded"]
        assert out["net"] == s("correct_new")-s("correct_old")
        return out
    cats = [group(cat, [r for r in per_object if r["category"]==cat]) for cat in meta["categories"]]
    store("categories.csv", cats)
    all_rows = group("all",per_object)
    for field in ("old","new","delta"):
        all_rows["category_"+field] = float(np.mean([r["instance_"+field] for r in cats]))
    values = np.array([[r["new_iou"]-r["old_iou"], r["small_new_sum"]-r["small_old_sum"],
                        r["small_n"], r["fixed"]-r["harmed"], 2048] for r in per_object])
    all_rows["ci95_pp"] = bootstrap(values, c)
    assert all_rows["small_n"] == 681
    for label in ("original", "new"):
        present = [r for r in per_part if 0 < r["gt"] <= 102]
        all_rows[label+"_small_missed"] = sum(r[label+"_points"] == 0 for r in present)
        all_rows[label+"_absent_false"] = sum(not r["gt"] and r[label+"_points"] > 0 for r in per_part)
    return all_rows


@torch.no_grad()
def main():
    setup()
    DEST.mkdir(exist_ok=True)
    paths = [LOG/"pointnet_xyz_b/checkpoints/best_model.pth", BASE/"mlp.pt", OUT/"context_labels_493.pt"]
    hashes = {p.name:sha(p) for p in paths}
    plan = read(HERE/"lock.json")
    locked = plan["choices"]["single"]
    assert locked["kind"] == "context_labels" and locked["cut"] == .05
    assert hashes[paths[2].name] == locked["weights"]["493"] and hashes["mlp.pt"] == plan["original"]
    model, _ = load_networks(False)
    gate = load_gate("context_labels", 493, 189)
    meta = read(DATA / "test/objects.json")
    assert len(meta["objects"]) == len(set(r[0] for r in meta["objects"])) == N
    assert meta["split"]["membership_sha256"] == read(BASE/"protocol.json")["split"]["membership_sha256"]
    x, c, y = [np.load(DATA / "test" / (k+".npy")) for k in ("x","c","y")]
    assert x.shape == (N,2048,3) and y.shape == (N,2048)
    preds = []
    for k in range(0, N, 8):
        sl = slice(k,k+8)
        xyz = torch.from_numpy(x[sl]).cuda()
        cat = torch.from_numpy(c[sl]).long().cuda()
        old = model(xyz.transpose(1,2), F.one_hot(cat,16).float())[0].argmax(-1)
        new = predict(model, None, gate, locked["kind"], locked["cut"], xyz, cat)
        preds.append(torch.stack([old, new]).byte().cpu().numpy())
        if k%800 == 0:
            print("objects", k, flush=True)
    prior, updated = np.concatenate(preds,axis=1)
    assert hashes == {p.name:sha(p) for p in paths}
    np.savez_compressed(OUT/"paired_predictions.npz", original=prior, new=updated)
    metrics = summarize(meta, c, y, prior, updated)
    print(metrics, flush=True)
    sampling = read(OLD / "metrics.json")["eval_sampling"]
    assert sampling["seed"] == 42 and sampling["npoints"] == 2048
    root = OLD / "all_predictions"
    with (root / "manifest.csv").open(encoding="utf-8-sig") as f:
        lookup = {r["object_id"]:r for r in csv.DictReader(f)}
    assert len(lookup) == N
    mismatch = 0
    for i, (oid, cat) in enumerate(meta["objects"]):
        entry = lookup[oid]
        assert entry["category"] == cat
        with np.load(root / entry["file"], allow_pickle=False) as data:
            assert np.array_equal(data["points"],x[i]) and np.array_equal(data["truth"],y[i])
            mismatch += int((data["prediction"]!=prior[i]).sum())
    audit = dict(torch=torch.__version__, hashes_before_and_after=hashes, sampling=sampling,
                 seed=493, cuts=[.20,.05], batch=8, paired_archive=N, archived_mismatches=mismatch)
    (DEST/"summary.json").write_text(json.dumps(dict(metrics=metrics,audit=audit),indent=2)+"\n",encoding="utf8")
    print(audit,flush=True)


if __name__ == "__main__":
    main()
