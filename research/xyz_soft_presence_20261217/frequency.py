"""Additional prior calculated from the 12,105 training objects only."""
from itertools import product
from common import (CACHE,HERE,LOCK,load,setup,measure,identity,save_csv,save_json,read)
from build import data, gpu
from soft import frequency_adjust
import torch
import numpy as np

PLAN = HERE/"frequency.json"


def train_prior():
    categories = data("train","c")
    counts = np.load(CACHE/"train.npz")["counts"]
    assert len(categories)==len(counts)==12105
    return np.stack([(counts[categories==j]>0).mean(0) for j in range(16)])


def candidates():
    for exponent in (4,16):
        for penalty,protection in [(0,0),(1,0),(2,0),(4,0),(8,0),(4,2),(8,2),(16,2)]:
            for boost in (0.,.5,1.,1.5,2.,3.):
                yield dict(penalty=penalty,boost=boost,protection=protection,exponent=exponent)


@torch.no_grad()
def main():
    setup()
    if PLAN.exists():
        raise FileExistsError("Frequency selection already locked")
    assert identity()==read(LOCK)["hashes"]
    ev,p,_,base = load("tune")
    anchor = measure(ev,base["no_presence"])
    prior = train_prior()
    freq = gpu(prior[ev.c]).float()
    rows = []
    for cfg in candidates():
        pred = frequency_adjust(p,ev.exists,freq,**cfg).argmax(2).cpu().numpy()
        stats = measure(ev,pred)
        ok = stats["small"]>=anchor["small"] and stats["missed"]<=anchor["missed"]
        rows.append(dict(**cfg,**stats,eligible=bool(ok)))
    def best(pool):
        return max(pool,key=lambda r:(r["instance"],-r["missed"],r["small"]))
    selected = dict(frequency=best(r for r in rows if r["eligible"]),
                    frequency_iou=best(rows))
    keys = next(candidates())
    settings = {name:{k:r[k] for k in keys} for name,r in selected.items()}
    save_csv("frequency_tune.csv",rows)
    save_json(PLAN,dict(frequency=prior.tolist(),settings=settings,selected=selected))
    print(selected)


if __name__=="__main__":
    main()
