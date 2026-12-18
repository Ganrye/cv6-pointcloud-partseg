"""Check the merged archive without importing training scripts or executing pickles."""
import csv
import json
from prepare import HERE, check, data, read, DATA
import numpy as np
import torch

SRC = HERE.parent / "chair_dino"


def rows(name):
    with (SRC/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    hashes = check()
    weights = torch.load(SRC/"retrieved.pt",map_location="cpu",weights_only=True)
    assert len(weights)==3
    for w in weights:
        gate = torch.nn.Sequential(torch.nn.Linear(78,48),torch.nn.ReLU(),torch.nn.Linear(48,24),
                                   torch.nn.ReLU(),torch.nn.Linear(24,4))
        gate.load_state_dict(w)
        assert all(t.isfinite().all() for t in w.values())
    ids = np.loadtxt(SRC/"train_ids.txt",dtype=int)
    assert len(ids)==len(set(ids))==1699 and ids.min()>=0 and ids.max()<12105
    meta = read(DATA/"test/objects.json")
    c = data("test","c")
    assert [meta["categories"][k] for k in c] == [r[1] for r in meta["objects"]]
    n = np.bincount(c)
    scores = rows("scores.csv")
    for row in scores:
        category = np.array([float(row[k]) for k in meta["categories"]])
        assert abs(category.mean()-float(row["Class"]))<1e-9
        assert abs(np.average(category,weights=n)-float(row["Instance"]))<1e-9
    avg = {r["model"]:r for r in scores if r["seed"]=="ensemble"}
    def delta(m,r,k):
        return float(avg[m][k])-float(avg[r][k])
    intervals = rows("interval.csv")
    for row in intervals:
        d = delta(row["model"],row["reference"],row["metric"])
        assert abs(d-float(row["delta"]))<1e-9
        assert float(row["low"])<=float(row["high"])
    cols = ["Instance","Class","small","accuracy",*meta["categories"]]
    changes = {k:delta("retrieved_sym","three_sym",k) for k in cols}
    net = round(changes["accuracy"]*len(c)*2048/100)
    assert net == 45124-35569
    out = dict(weight_sha256=hashes,gate_shapes=[list(t.shape) for t in weights[0].values()],
               gates=len(weights),visual_indices=len(ids),score_rows=len(scores),interval_deltas=len(intervals),
               reported_delta_pp=changes,net_correct=net)
    (HERE/"archive_check.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
