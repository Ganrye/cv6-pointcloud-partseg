"""Follow-up prompted by validation: limit whole-part suppression to weak predictions.
The primary selection in study.py remains unchanged.
"""
import sys
import numpy as np
import torch
from build import HERE, CACHE, BASE, setup, read, audit, sha
from methods import Experiment, suppress
from presence import PATH
from study import PLAN, store, json_out, contribution
from paired import bootstrap

GUARD = HERE/"guard.json"


def gated(p,exists,threshold,max_count,max_peak):
    n = torch.zeros_like(exists)
    n.scatter_add_(1,p.argmax(2),torch.ones_like(p[...,0]))
    protect = (n>max_count)|(p.amax(1)>=max_peak)
    return suppress(p,exists.masked_fill(protect,1.),threshold).argmax(2).cpu().numpy()


@torch.no_grad()
def main(mode):
    setup()
    plan = read(PLAN)
    assert audit()==plan["hashes"]==read(CACHE/"complete.json")
    assert sha(PATH)==plan["presence"]
    protocol = read(BASE/"protocol.json")
    assert mode in ("tune","review","test")
    ev = Experiment("test",np.arange(2874)) if mode=="test" else Experiment("val",protocol[mode])
    cfg = plan["configs"]["adaptive_presence_mirror"]
    p = ev.reflect(ev.combine(ev.distribution(cfg["retrieval"]),cfg["scale"]),cfg["mirror"])
    prev = ev.predict_config(plan["configs"]["previous"])
    baseline,_ = ev.metrics(prev)
    if mode=="tune":
        if GUARD.exists():
            raise FileExistsError("Selection already locked")
        rows = []
        for count in (0,1,3,8,16,32):
            for peak in (.5,.65,.8,1.01):
                pred = gated(p,ev.exists,cfg["threshold"],count,peak)
                stats,_ = ev.metrics(pred)
                eligible = stats["small"]>=baseline["small"] and stats["category"]>=baseline["category"]
                rows.append(dict(count=count,peak=peak,eligible=bool(eligible),**stats))
        store("guard_tune.csv",rows)
        selected = max((r for r in rows if r["eligible"]),key=lambda r:r["instance"])
        print(selected)
        json_out(GUARD,selected)
        return
    guard = read(GUARD)
    result = gated(p,ev.exists,cfg["threshold"],guard["count"],guard["peak"])
    # At identical mixing strength and point temperature, separate variable K
    # from descriptor-based reweighting. No retuning.
    gap,temp,beta = cfg["retrieval"]
    rows = []
    ref = contribution(ev,prev)
    for name,pred in [
            ("guarded",result),
            ("fixed20_similarity",ev.predict_config(dict(plan["configs"]["adaptive"],retrieval=[0.,temp,beta]))),
            ("variable_only",ev.predict_config(dict(plan["configs"]["previous"],retrieval=[gap,12,0])))]:
        stats,_ = ev.metrics(pred)
        change = contribution(ev,pred)
        change[:,[0,1,3]] -= ref[:,[0,1,3]]
        intervals = bootstrap(change,ev.c)
        ct = ev.count(pred)
        rows.append(dict(method=name,**stats,delta=stats["instance"]-baseline["instance"],
                         low=intervals["instance"][0],high=intervals["instance"][1],
                         absent_fp=((ct>0)&(ev.gt==0)).sum(),small_missed=((ct==0)&ev.small).sum()))
        print(mode,rows[-1])
    store("guard_"+mode+".csv",rows)
    np.save(CACHE/("guard_"+mode+".npy"),result.astype(np.uint8))


if __name__=="__main__":
    main(sys.argv[1])
