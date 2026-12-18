"""Compare the frozen spatial rules with stored same-point XYZ baselines."""
import sys
from inputs import HERE,CACHE,setup,read,write,check,sha,dump
from select_settings import LOCK,metrics
from spatial import Study
from targeted import PLAN as EXTRA, focused
from audit_results import compute
from paired import bootstrap
import numpy as np
import torch


def evidence(ev,pred):
    iou,gt,found,hits = compute(ev.y,pred,ev.legal)
    obj = iou.sum(1)/ev.k
    values = np.column_stack((obj,(iou*ev.small).sum(1),ev.small.sum(1),hits,np.full(ev.n,2048)))
    return values,found,iou


def compare(ev,old,new,before,after):
    a,had,iou_a = before
    b,has,iou_b = after
    diff = b.copy()
    diff[:,[0,1,3]] -= a[:,[0,1,3]]
    ci = bootstrap(diff,ev.c)
    absent = ((iou_b-iou_a)*(ev.gt==0)).sum(1)/ev.k
    recovered = (had==0)&(has>0)&ev.small
    return dict(delta=100*diff[:,0].mean(),small_delta=100*diff[:,1].sum()/diff[:,2].sum(),
                absent_pp=100*absent.mean(),present_pp=100*(diff[:,0]-absent).mean(),
                improved=(diff[:,0]>1e-10).sum(),worse=(diff[:,0]<-1e-10).sum(),
                fixed=((old!=ev.y)&(new==ev.y)).sum(),harmed=((old==ev.y)&(new!=ev.y)).sum(),
                recovered=recovered.sum(),recovered_with_hit=(recovered&(iou_b>0)).sum(),
                new_misses=((had>0)&(has==0)&ev.small).sum(),
                **{key+"_"+tail:limits[i] for key,limits in ci.items() for i,tail in enumerate(("low","high"))})


@torch.no_grad()
def main(stage,after_fusion=False):
    assert stage in ("review","test")
    setup()
    plan = read(LOCK)
    assert plan["hashes"]==check()
    assert all(sha(CACHE/name)==value for name,value in plan["models"].items())
    s = Study(stage,after_fusion)
    prefix = "fused_" if after_fusion else ""
    ev = s.ev
    preds = dict(s.prev)
    primary = "shape_"+plan["primary"]
    for variant in plan["variants"]:
        terms = s.terms(variant)
        for name,cfg in plan["settings"].items():
            if variant=="shape" or name in (plan["primary"],"iou"):
                preds[variant+"_"+name] = s.decide(terms,cfg).astype("uint8")
        del terms
    for name,cfg in read(EXTRA)["settings"].items():
        preds[name] = s.decide(focused(s,"shape"),cfg).astype("uint8")
    scores,category,contrasts = [],[],[]
    parts = {}
    for name,pred in preds.items():
        row = metrics(ev,pred)
        print(stage,name,*(round(v,4) for v in row.values()),flush=True)
        scores.append(dict(method=name,**row))
        parts[name] = evidence(ev,pred)
        stats,found,iou = parts[name]
        for k,cat in enumerate(ev.categories):
            use = ev.c==k
            category.append(dict(method=name,category=cat,n=use.sum(),instance=100*stats[use,0].mean(),
                                 missed=((found[use]==0)&ev.small[use]).sum(),
                                 zero_hit=((iou[use]==0)&ev.small[use]).sum(),
                                 absent_fp=((found[use]>0)&(ev.gt[use]==0)).sum()))
    write(prefix+stage+".csv",scores)
    write(prefix+stage+"_categories.csv",category)
    for name in (primary,"shape_iou"):
        refs = ["no_presence","hard","guarded","balanced","frequency","frequency_iou",
                "prob_"+name[6:],"local_"+name[6:],"graph_"+name[6:]]
        for ref in refs:
            contrasts.append(dict(method=name,reference=ref,**compare(ev,preds[ref],preds[name],parts[ref],parts[name])))
    write(prefix+stage+"_paired.csv",contrasts)
    np.savez_compressed(CACHE/(prefix+stage+"_labels.npz"),**{k:v.astype(np.uint8) for k,v in preds.items()})
    if stage=="test":
        indices = list(zip(*np.nonzero(ev.small)))
        point_rows = []
        for i,j in indices:
            oid,cat = ev.meta["objects"][i]
            item = dict(id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
            for name,(_,found,iou) in parts.items():
                item[name+"_n"] = found[i,j]
                item[name+"_iou"] = iou[i,j]
            point_rows.append(item)
        write(prefix+"small_parts.csv",point_rows)
        assert len(point_rows)==681
    assert plan["hashes"]==check()


if __name__=="__main__":
    main(sys.argv[1],"--after-fusion" in sys.argv)
