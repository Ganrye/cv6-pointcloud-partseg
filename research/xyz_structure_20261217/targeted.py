"""Supplementary spatial rescue rule motivated by first validation review."""
from inputs import HERE,SOFT,read,check,dump,write,setup,gpu
from spatial import Study,adjust
from select_settings import LOCK,metrics,settings,best
import torch

PLAN = HERE/"targeted.json"


def focused(s,variant):
    local,risk,rescue = s.terms(variant)
    freq = gpu(read(SOFT/"frequency.json")["frequency"]).float()[gpu(s.ev.c).long()][:,None]
    # Favor rescuing likely parts with physical support. Use local 4-NN support
    # relative to the part's strongest point, not a majority of hard labels.
    field = torch.zeros(len(s.i),2048,device=s.p.device)
    near = s.point[...,3]
    peak = s.point[...,:1,0]
    affinity = (near/peak.clamp_min(.05)).clamp(max=1)
    support = torch.sigmoid(8*(affinity-.25))
    field.scatter_(1,s.idx,support)
    evidence = torch.zeros_like(s.p)
    evidence[s.i,:,s.j] = field.gather(1,s.inverse[s.i])
    # High-frequency classes get less suppression even for weak presence.
    return local,risk*(1-freq.pow(12)),rescue*freq.pow(6)*evidence


@torch.no_grad()
def tune():
    setup()
    assert read(LOCK)["hashes"]==check()
    if PLAN.exists():
        raise FileExistsError(PLAN)
    s = Study("tune")
    terms = focused(s,"shape")
    base = metrics(s.ev,s.prev["no_presence"])
    rows = []
    for strength in (0.,.25):
        for penalty in (0.,1.,3.,6.,10.):
            for boost in (.75,1.5,2.5,4.):
                cfg = dict(strength=strength,penalty=penalty,boost=boost)
                m = metrics(s.ev,s.decide(terms,cfg))
                eligible = m["missed"]<=base["missed"] and m["zero_hit"]<=base["zero_hit"] and m["small"]>=base["small"]
                rows.append(dict(**cfg,**m,eligible=eligible))
    write("targeted_tuning.csv",rows)
    pool = [r for r in rows if r["eligible"]]
    winner = best(pool or rows)
    plan = dict(targeted=winner,targeted_iou=best(rows))
    print(plan,flush=True)
    dump(PLAN,dict(eligible=len(pool),tune=plan,settings={k:settings(v) for k,v in plan.items()}))


if __name__=="__main__":
    tune()
