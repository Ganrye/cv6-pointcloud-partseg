"""Freeze coefficients using the 930 tune objects, without review or test metrics."""
import itertools
from inputs import HERE,CACHE,setup,check,read,dump,write
from spatial import Study
from fit import VARIANTS
from audit_results import compute
import torch
import numpy as np

LOCK = HERE/"selection.json"
KEYS = ("strength","penalty","boost")


def metrics(ev,pred):
    iou,gt,found,hits = compute(ev.y,pred,ev.legal)
    obj = iou.sum(1)/ev.k
    cats = np.bincount(ev.c,weights=obj)/np.bincount(ev.c)
    return dict(instance=float(100*obj.mean()),category=float(100*cats.mean()),
                small=float(100*iou[ev.small].mean()),accuracy=float(100*hits.sum()/ev.y.size),
                missed=int(((found==0)&ev.small).sum()),zero_hit=int(((iou==0)&ev.small).sum()),
                absent_fp=int(((gt==0)&(found>0)).sum()))


def best(rows):
    return max(rows,key=lambda r:(r["instance"],r["small"],-r["missed"]))


def settings(row):
    return {k:row[k] for k in KEYS}


@torch.no_grad()
def main():
    setup()
    if LOCK.exists():
        raise FileExistsError("Spatial settings already locked")
    initial = check()
    training = read(CACHE/"fit.json")
    assert initial==training["before"]
    s = Study("tune")
    refs = {k:metrics(s.ev,v) for k,v in s.prev.items()}
    base = refs["no_presence"]
    print("base",base,flush=True)
    terms = s.terms("shape")
    rows = []
    for strength,penalty,boost in itertools.product((0.,.25,.5,.75,1.),(0.,.5,1.5,3.,5.),(0.,.5,1.,2.)):
        cfg = dict(strength=strength,penalty=penalty,boost=boost)
        pred = s.decide(terms,cfg)
        m = metrics(s.ev,pred)
        if not any(cfg.values()):
            assert np.array_equal(pred,s.prev["no_presence"])
        good = m["missed"]<=base["missed"] and m["zero_hit"]<=base["zero_hit"] and m["small"]>=base["small"]
        rows.append(dict(**cfg,**m,eligible=good))
    write("tuning.csv",rows)
    chosen = dict(balanced=best(r for r in rows if r["eligible"]),iou=best(rows),
                  point_only=best(r for r in rows if r["penalty"]==0 and r["boost"]==0),
                  region_only=best(r for r in rows if r["strength"]==0))
    joint = [r for r in rows if r["missed"]<base["missed"] and r["instance"]>base["instance"] and r["zero_hit"]<=base["zero_hit"]]
    if joint:
        chosen["joint"] = best(joint)
    chosen["recall"] = min(rows,key=lambda r:(r["zero_hit"],r["missed"],-r["instance"]))
    primary = "balanced" if any(settings(chosen["balanced"]).values()) else ("joint" if joint else "iou")
    cfgs = {name:settings(row) for name,row in chosen.items()}
    assert check()==initial
    dump(LOCK,dict(hashes=initial,models=training["models"],primary=primary,settings=cfgs,
                   tune=chosen,reference=refs,variants=VARIANTS))
    for name,row in chosen.items():
        print(name,row)


if __name__=="__main__":
    main()
