"""Fine-tune grouped gates from each locked 189-D gate, using only train and val."""
import argparse
import copy
import csv
import json
import os

import numpy as np
import torch
from torch.nn import functional as F

from experiment import BASE, DATA, HERE, OUT, SEEDS, Evaluation, read, setup, sha, scores, splits
from compare import ci, load_gate, average
from routes import SCHEMES, LARGE, routes, spread

RUN = os.environ.get("ROUTING_RUN", "routing")
if not RUN.startswith("routing") or not RUN.replace("_", "").isalnum():
    raise ValueError("Use a local routing run name such as routing_repeat")
DEST = HERE / RUN
CACHE = OUT / RUN
CUT = .05
EPOCHS = 4


def csv_out(filename, rows):
    with (DEST/filename).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(filename, payload):
    (DEST/filename).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def fine(model, x, y, u, indices, seed):
    model = copy.deepcopy(model).train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0005)
    for ep in range(EPOCHS):
        ids = np.random.default_rng(seed+2000+ep).permutation(indices)
        for idx in torch.from_numpy(ids).cuda().split(2048):
            z = model(x[idx])
            loss = F.cross_entropy(z[:, :3], y[idx]) + .15*F.smooth_l1_loss(z[:,3],u[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def route_set(split, threshold):
    xyz = np.load(DATA/split.split/"x.npy",mmap_mode="r")
    return routes(split.meta,split.cat,xyz,split.first,threshold)


def train_all():
    setup()
    if CACHE.exists() and any(CACHE.iterdir()):
        raise FileExistsError("Existing results are protected. Set ROUTING_RUN to a new name.")
    DEST.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    train,val,protocol = splits()
    plan = read(HERE/"lock.json")["choices"]["single"]
    assert plan["kind"] == "context_labels" and plan["cut"] == CUT
    for seed in SEEDS:
        assert sha(OUT/f"context_labels_{seed}.pt") == plan["weights"][str(seed)]
    median = float(np.median(spread(np.load(DATA/"train/x.npy",mmap_mode="r"))))
    tr, va = route_set(train,median), route_set(val,median)
    counts = []
    for name in SCHEMES:
        for j in np.unique(tr[name]):
            counts.append(dict(scheme=name,group=int(j),train_n=int((tr[name]==j).sum()),
                               train_points=int((tr[name][train.objects]==j).sum()),
                               tune_n=int((va[name][protocol["tune"]]==j).sum()),
                               review_n=int((va[name][protocol["review"]]==j).sum())))
    csv_out("groups.csv",counts)
    settings = dict(seed=list(SEEDS),original=plan["weights"],cut=CUT,epochs=EPOCHS,lr=.0003,
                    median=median,large=sorted(LARGE),protocol=sha(BASE/"protocol.json"),
                    choose="highest tune mean instance among grouped models; fixed 0.05 for all")
    dump("protocol.json",settings)
    x = train.inputs("context_labels")
    v = val.inputs("context_labels")
    y = torch.as_tensor(train.targets,device="cuda")
    u = torch.as_tensor(train.util,device="cuda")
    ev = Evaluation(val,protocol["tune"])
    candidates = []
    for name in ["unchanged",*SCHEMES]:
        rows = []
        for seed in SEEDS:
            initial = load_gate("context_labels",seed,189)
            if name=="unchanged":
                out = scores(initial,v)[0]
            else:
                out = np.full(len(v),np.nan,dtype=np.float32)
                weights = {}
                for j in np.unique(tr[name]):
                    indices = np.flatnonzero(tr[name][train.objects]==j)
                    positions = np.flatnonzero(va[name][val.objects]==j)
                    net = fine(initial,x,y,u,indices,seed)
                    if len(positions):
                        out[positions] = scores(net,v[torch.as_tensor(positions,device="cuda")])[0]
                    weights[int(j)] = net.cpu().state_dict()
                path = CACHE/f"{name}_{seed}.pt"
                if path.exists():
                    raise FileExistsError(f"Use a fresh routing cache to avoid overwriting {path}")
                torch.save(weights,path)
            assert np.isfinite(out).all()
            np.save(CACHE/f"{name}_{seed}.npy",out)
            metrics,_ = ev.result(out[ev.mask]>CUT)
            rows.append(metrics)
            print(name,seed,metrics,flush=True)
        candidates.append(dict(scheme=name,**average(rows)))
    csv_out("tune.csv",candidates)
    winner = max(candidates[2:],key=lambda r:r["instance"])
    dump("selection.json",dict(winner=winner,protocol=settings,results=candidates,
                                score_hashes={p.name:sha(p) for p in CACHE.glob("*.npy")}))


def review():
    setup()
    _,val,protocol = splits()
    selected = read(DEST/"selection.json")
    assert selected["protocol"]["protocol"] == sha(BASE/"protocol.json")
    assert selected["protocol"]["cut"] == CUT
    ev = Evaluation(val,protocol["review"])
    tr = route_set(val,selected["protocol"]["median"])
    rows, summary, categories = [], [], []
    x = val.inputs("context_labels")
    for name in ["unchanged",*SCHEMES]:
        data, ious = [], []
        for seed in SEEDS:
            path = CACHE/f"{name}_{seed}.npy"
            assert sha(path) == selected["score_hashes"][path.name]
            scores_array = np.load(path)
            if name != "unchanged":
                weights = torch.load(CACHE/f"{name}_{seed}.pt",map_location="cpu",weights_only=True)
                model = load_gate("context_labels",seed,189)
                for group, state in weights.items():
                    mask = np.flatnonzero(tr[name][val.objects]==group)
                    if len(mask):
                        model.load_state_dict(state)
                        np.testing.assert_array_equal(scores(model,x[torch.as_tensor(mask,device="cuda")])[0],
                                                      scores_array[mask])
            m, obj = ev.result(scores_array[ev.mask] > CUT)
            data.append(m)
            ious.append(obj)
            rows.append(dict(scheme=name,seed=seed,**m))
        mean_obj = np.mean(ious,axis=0)
        if name == "unchanged":
            ref = mean_obj
            assert abs(ref.mean() - read(HERE/"summary.json")["review"]["context_labels"]["instance"]) < 1e-7
        if name == "shared":
            shared = mean_obj
        delta = mean_obj-ref
        lo,hi = ci(delta,ev.c)
        summary.append(dict(scheme=name,**average(data),delta_pp=float(delta.mean()),lo=lo,hi=hi,
                            vs_shared_pp=float((mean_obj-shared).mean()) if name!="unchanged" else ""))
        for c,cat in enumerate(val.meta["categories"]):
            categories.append(dict(scheme=name,category=cat,n=int((ev.c==c).sum()),
                                   delta_pp=float(delta[ev.c==c].mean())))
    csv_out("review.csv",summary)
    csv_out("seeds.csv",rows)
    csv_out("categories.csv",categories)
    print("preselected",selected["winner"])
    for row in summary:
        print(row)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","review"])
    (train_all if parser.parse_args().stage=="train" else review)()
