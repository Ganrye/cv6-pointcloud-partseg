"""Fit no parameters on review or test. Lock on 930 tuning objects."""
import csv
import json
import sys
from itertools import product
from build import HERE, CACHE, BASE, OLD, read, sha, setup, audit, POOL
from methods import Experiment, pool_size
from presence import PATH
import torch
import numpy as np
import paired

DEFAULT = dict(retrieval=None,scale=1.,threshold=0.,mirror="old")
METRICS = ("instance","category","small","accuracy")
PLAN = HERE/"selection.json"


def store(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_out(path,rec):
    path.write_text(json.dumps(rec,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def tune(ev):
    curves = []
    def measure(kind,prob,cfg):
        pred = ev.final(prob,cfg["threshold"])
        scores,_ = ev.metrics(pred)
        curves.append(dict(stage=kind,**cfg,**scores))
        return scores["instance"]
    ref = ev.combine(ev.v,1.)
    old = ev.reflect(ref,"old")
    measure("previous",old,DEFAULT)
    def best(stage):
        return max((r for r in curves if r["stage"]==stage),key=lambda r:r["instance"])
    for threshold in (.15,.30,.45,.55,.65,.75,.85):
        measure("presence",old,dict(DEFAULT,threshold=threshold))
    for mode in ("patch","hybrid","confidence","mutual"):
        measure("mirror",ev.reflect(ref,mode),dict(DEFAULT,mirror=mode))
    for spec in ([0.,12,0],[0.,28,0],[.015,12,30],[.035,12,30],[.07,12,30],
                 [.015,28,30],[.035,28,30],[.07,28,30],[.035,50,60],[.07,50,60]):
        v = ev.distribution(spec)
        for scale in (.8,1.,1.2):
            cfg = dict(DEFAULT,retrieval=spec,scale=scale)
            measure("adaptive" if spec[0] else "fixed20",ev.reflect(ev.combine(v,scale),"old"),cfg)
    a = best("adaptive")
    m = best("mirror")["mirror"]
    t = best("presence")["threshold"]
    configs = {}
    for enabled in (False,True):
        p = ev.combine(ev.distribution(a["retrieval"]),a["scale"]) if enabled else ref
        for use_m in (False,True):
            mode = m if use_m else "old"
            prob = ev.reflect(p,mode)
            for use_t in (False,True):
                name = "_".join(k for k,flag in zip(("adaptive","presence","mirror"),(enabled,use_t,use_m)) if flag)
                cfg = dict(retrieval=a["retrieval"] if enabled else None,scale=a["scale"] if enabled else 1.,
                           threshold=t if use_t else 0.,mirror=mode)
                configs[name or "previous"] = cfg
                measure("combined",prob,cfg)
    store("tuning.csv",curves)
    winner = best("combined")
    name = next(k for k,v in configs.items() if all(winner[key]==v[key] for key in v))
    configs["fixed20"] = {k:best("fixed20")[k] for k in DEFAULT}
    configs["fixed5_scaled"] = dict(DEFAULT,scale=a["scale"])
    configs["fixed20_matched"] = dict(DEFAULT,retrieval=[0.,a["retrieval"][1],0],scale=a["scale"])
    plan = dict(criterion="highest tune Instance among eight combinations after one-factor sweeps",
                primary=name,configs=configs,hashes=audit(),presence=sha(PATH))
    json_out(PLAN,plan)
    print("LOCK",name, winner,flush=True)
    for k in ("previous","adaptive","presence","mirror","fixed20"):
        print(best(k),flush=True)
    return plan


def contribution(ev,pred):
    tp = ev.count(np.where(ev.y==pred,ev.y,0))
    correct = (ev.y==pred).sum(1)
    tp[:,0] -= 2048-correct
    union = ev.gt+ev.count(pred)-tp
    iou = np.divide(tp,union,out=np.ones_like(tp,dtype=float),where=union>0)
    return np.stack([(iou*ev.legal).sum(1)/ev.k,(iou*ev.small).sum(1),ev.small.sum(1),
                     correct,np.full(ev.n,2048)],1)


def report(ev,plan,label):
    scores,per_cat,all_pred = [],[],{}
    prev = ev.predict_config(DEFAULT)
    reference = ev.predict(read(OLD/"lock.json")["grouped"],True)
    assert np.array_equal(prev,reference)
    with (OLD/(label+".csv")).open(encoding="utf-8-sig") as f:
        old = next(r for r in csv.DictReader(f) if r["model"]=="grouped")
    prior,orig = ev.metrics(prev)
    assert all(abs(prior[k]-float(old[k]))<1e-8 for k in METRICS)
    k = pool_size(ev.sim,plan["configs"]["adaptive"]["retrieval"][0]).cpu().numpy()
    for name,cfg in plan["configs"].items():
        pred = ev.predict_config(cfg)
        assert (pred<ev.k[:,None]).all()
        all_pred[name] = pred
        result,obj = ev.metrics(pred)
        fixed = (prev!=ev.y)&(pred==ev.y)
        harmed = (prev==ev.y)&(pred!=ev.y)
        ct = ev.count(pred)
        row = dict(method=name,**result,delta=result["instance"]-prior["instance"],
                   fixed=fixed.sum(),harmed=harmed.sum(),net=fixed.sum()-harmed.sum(),
                   absent_fp=((ct>0)&(ev.gt==0)).sum(),small_missed=((ct==0)&ev.small).sum(),
                   missed=((ct==0)&(ev.gt>0)).sum())
        scores.append(row)
        print(label,name,*[round(float(x),4) for x in list(row.values())[1:6]],row["absent_fp"],row["small_missed"],flush=True)
        for j,category in enumerate(ev.categories):
            sel = ev.c==j
            per_cat.append(dict(method=name,category=category,n=sel.sum(),mean_pool=k[sel].mean(),
                                iou=100*obj[sel].mean(),delta=100*(obj[sel]-orig[sel]).mean(),
                                net=fixed[sel].sum()-harmed[sel].sum()))
    store(label+".csv",scores)
    store(label+"_categories.csv",per_cat)
    selected = all_pred[plan["primary"]]
    delta = contribution(ev,selected)
    delta[:,[0,1,3]] -= contribution(ev,prev)[:,[0,1,3]]
    counts = dict(mean_pool=float(k.mean()),min_pool=int(k.min()),max_pool=int(k.max()),
                  counts=np.bincount(k,minlength=POOL+1).tolist(),ci95_pp=paired.bootstrap(delta,ev.c))
    threshold = plan["configs"]["presence"]["threshold"]
    present = ev.exists.cpu().numpy()>=threshold
    counts["presence"] = dict(threshold=threshold,gt_present=int((ev.gt>0).sum()),
                              gt_absent=int(((ev.gt==0)&ev.legal).sum()),
                              false_presence=int(((ev.gt==0)&present&ev.legal).sum()),
                              false_absence=int(((ev.gt>0)&~present).sum()))
    json_out(HERE/(label+"_audit.json"),counts)
    np.savez_compressed(CACHE/(label+"_predictions.npz"),**{key:pred.astype("uint8") for key,pred in all_pred.items()})
    if label=="test":
        paired.DEST = HERE/"paired"
        paired.DEST.mkdir(exist_ok=True)
        check = paired.summarize(ev.meta,ev.c,ev.y+ev.off[:,None],prev+ev.off[:,None],selected+ev.off[:,None])
        expected = next(r for r in scores if r["method"]==plan["primary"])
        for key in METRICS:
            assert abs(check[key+"_new"]-expected[key])<1e-8
            assert np.allclose(check["ci95_pp"][key],counts["ci95_pp"][key])
        json_out(paired.DEST/"summary.json",check)


@torch.no_grad()
def main():
    setup()
    protocol = read(BASE/"protocol.json")
    mode = sys.argv[1]
    if mode=="tune":
        if PLAN.exists():
            raise FileExistsError("Use the existing locked selection for review/test.")
        tune(Experiment("val",protocol["tune"]))
        return
    assert mode in ("review","test")
    plan = read(PLAN)
    assert plan["hashes"]==audit()==read(CACHE/"complete.json")
    assert sha(PATH)==plan["presence"]
    if mode=="review":
        report(Experiment("val",protocol["review"]),plan,mode)
    else:
        report(Experiment("test",np.arange(2874)),plan,mode)
    assert audit()==plan["hashes"] and sha(PATH)==plan["presence"]


if __name__=="__main__":
    main()
