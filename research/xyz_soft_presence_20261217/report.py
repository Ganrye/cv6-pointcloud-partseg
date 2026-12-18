"""Run the same locked comparisons on review and test, never fit on either."""
import csv
import sys
from common import (HERE, LOCK, CACHE, SRC, load, setup, identity, save_csv, save_json,
                    contribution, bootstrap, measure, read, sha)
from soft import adjust, frequency_adjust
from frequency import PLAN, train_prior
from build import gpu
import torch
import numpy as np

CACHE_NEW = HERE/"cache"
PAIR = HERE/"comparison.json"


def freeze():
    if PAIR.exists():
        raise FileExistsError("Comparison already locked.")
    first,second = read(LOCK),read(PLAN)
    settings = first["settings"]
    # Supplement with the best trial strictly improving both objectives vs no presence.
    anchor = first["controls"]["no_presence"]
    with (HERE/"tune.csv").open(encoding="utf-8-sig") as f:
        trials = list(csv.DictReader(f))
    joint = max((r for r in trials if int(r["missed"])<anchor["missed"] and
                 float(r["instance"])>anchor["instance"]),key=lambda r:float(r["instance"]))
    settings["joint"] = {k:float(joint[k]) for k in settings["balanced"]}
    save_json(PAIR,dict(soft=settings,frequency=second["settings"],joint_tune=joint,
                        main=first["primary"],hashes=identity(),selection=sha(LOCK),prior=sha(PLAN)))
    print("joint",joint)


def compare(ev,old,new):
    before,after = contribution(ev,old),contribution(ev,new)
    diff = after.copy()
    diff[:,[0,1,3]] -= before[:,[0,1,3]]
    limits = bootstrap(diff,ev.c)
    had,has = ev.count(old)>0,ev.count(new)>0
    fixed = (new==ev.y)&(old!=ev.y)
    harmed = (new!=ev.y)&(old==ev.y)
    benefit = ev.small&~had&has
    harm = ev.small&had&~has
    absent = ((had.astype(int)-has.astype(int))*(ev.gt==0)).sum(1)/ev.k
    return dict(delta_instance=100*diff[:,0].mean(),
                delta_small=100*diff[:,1].sum()/diff[:,2].sum(),
                absent_contribution=100*absent.mean(),present_contribution=100*(diff[:,0]-absent).mean(),
                improved=int((diff[:,0]>1e-10).sum()),degraded=int((diff[:,0]<-1e-10).sum()),
                fixed=int(fixed.sum()),harmed=int(harmed.sum()),
                recovered=int(benefit.sum()),new_misses=int(harm.sum()),
                **{metric+"_"+name:bounds[i] for metric,bounds in limits.items()
                   for i,name in enumerate(("low","high"))})


@torch.no_grad()
def main(stage):
    setup()
    if stage=="freeze":
        freeze()
        return
    assert stage in ("review","test")
    plan = read(PAIR)
    assert identity()==plan["hashes"]==read(LOCK)["hashes"]
    assert sha(LOCK)==plan["selection"] and sha(PLAN)==plan["prior"]
    ev,p,fixed,preds = load(stage)
    freq = np.array(read(PLAN)["frequency"])
    assert np.array_equal(freq,train_prior())
    prior = gpu(freq[ev.c]).float()
    def record(name,z):
        assert torch.isfinite(z).all() and (z>=0).all()
        assert torch.allclose(z.sum(2),torch.ones_like(z[...,0]),atol=2e-5)
        pred = z.argmax(2).cpu().numpy()
        assert (pred<ev.k[:,None]).all()
        preds[name] = pred
    for name,cfg in plan["soft"].items():
        record(name,adjust(p,ev.exists,**cfg))
    for name,cfg in plan["frequency"].items():
        record(name,frequency_adjust(p,ev.exists,prior,**cfg))
    for name in ("balanced","overall","joint"):
        record("fixed_"+name,adjust(fixed,ev.exists,**plan["soft"][name]))
    totals,details,contrasts = [],[],[]
    for name,pred in preds.items():
        scores = measure(ev,pred)
        print(stage,name,*[round(v,4) for v in scores.values()],flush=True)
        totals.append(dict(method=name,**scores))
        refs = ("fixed_none","fixed_hard") if name.startswith("fixed_") else ("no_presence","hard","guarded")
        if name in refs:
            continue
        for ref in refs:
            contrasts.append(dict(method=name,reference=ref,**compare(ev,preds[ref],pred)))
        ct = ev.count(pred)
        obj = contribution(ev,pred)[:,0]
        ref_obj = contribution(ev,preds[refs[1]])[:,0]
        for j,cat in enumerate(ev.categories):
            ix = ev.c==j
            details.append(dict(method=name,category=cat,objects=int(ix.sum()),instance=100*obj[ix].mean(),
                                delta_vs_hard=100*(obj[ix]-ref_obj[ix]).mean(),
                                missed=int(((ct[ix]==0)&ev.small[ix]).sum()),
                                absent_fp=int(((ct[ix]>0)&(ev.gt[ix]==0)).sum())))
    save_csv(stage+".csv",totals)
    save_csv(stage+"_comparisons.csv",contrasts)
    save_csv(stage+"_categories.csv",details)
    CACHE_NEW.mkdir(exist_ok=True)
    np.savez_compressed(CACHE_NEW/(stage+".npz"),**{k:v.astype("uint8") for k,v in preds.items()})
    assert identity()==plan["hashes"]


if __name__=="__main__":
    main(sys.argv[1])
