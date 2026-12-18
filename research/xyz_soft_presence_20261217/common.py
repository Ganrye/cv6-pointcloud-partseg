"""Read the previous XYZ experiment without changing its results."""
import csv
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
SRC = HERE.parent/"xyz_adaptive_20261217"
sys.path.insert(0,str(SRC))
from build import BASE, CACHE, audit, read, setup, sha
from presence import PATH
from methods import Experiment
from guard import gated
from study import PLAN, contribution
from paired import bootstrap
import numpy as np
import torch

LOCK = HERE/"selection.json"


def identity():
    prior = read(PLAN)
    assert audit()==prior["hashes"]==read(CACHE/"complete.json")
    assert sha(PATH)==prior["presence"]
    return dict(**prior["hashes"],presence=sha(PATH),plan=sha(PLAN),guard=sha(SRC/"guard.json"))


def save_csv(filename,rows):
    with (HERE/filename).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_json(path,body):
    path.write_text(json.dumps(body,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def load(stage):
    assert stage in ("tune","review","test")
    protocol = read(BASE/"protocol.json")
    ev = Experiment("test",np.arange(2874)) if stage=="test" else Experiment("val",protocol[stage])
    cfg = read(PLAN)["configs"]["adaptive_presence_mirror"]
    v = ev.distribution(cfg["retrieval"])
    p = ev.reflect(ev.combine(v,cfg["scale"]),cfg["mirror"])
    fixed = ev.reflect(ev.combine(ev.v,1.),cfg["mirror"])
    del ev.scores,ev.labels,ev.weights,ev.patch,ev.p,ev.v
    guard = read(SRC/"guard.json")
    baselines = dict(no_presence=ev.final(p,0),hard=ev.final(p,cfg["threshold"]),
                     guarded=gated(p,ev.exists,cfg["threshold"],guard["count"],guard["peak"]),
                     fixed_none=ev.final(fixed,0),fixed_hard=ev.final(fixed,cfg["threshold"]))
    if stage!="tune":
        with np.load(CACHE/(stage+"_predictions.npz")) as prev:
            for key,old in [("no_presence","adaptive_mirror"),("hard","adaptive_presence_mirror"),
                            ("fixed_none","mirror"),("fixed_hard","presence_mirror")]:
                assert np.array_equal(baselines[key],prev[old]),key
        assert np.array_equal(baselines["guarded"],np.load(CACHE/("guard_"+stage+".npy")))
    for z in (p,fixed):
        assert torch.allclose(z.sum(-1),torch.ones_like(z[...,0]),atol=2e-5)
    return ev,p,fixed,baselines


def measure(ev,pred):
    scores,_ = ev.metrics(pred)
    n = ev.count(pred)
    return dict(**scores,missed=int(((n==0)&ev.small).sum()),
                absent_fp=int(((n>0)&(ev.gt==0)).sum()))
