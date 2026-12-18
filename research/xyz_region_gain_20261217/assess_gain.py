"""Freeze validation choices before evaluating review/test. Never use GT as a feature."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from gain_data import (ROOT,PREV,BASE,CACHE,BANK,TRACKS,MODES,DATA,data,read,sha,dump,
                       setup,fingerprint,gain)
from gain_net import LOSSES,TRAINED,dataset,write,estimate
from audit_results import compute
from evaluate_spatial import compare,evidence as counts

LOCKED = ROOT/"selection.json"
CUTS = (0.,.001,.003,.01,.03,-.001,-.003,-.01)


def context(stage):
    split = "test" if stage=="test" else "val"
    ids = np.arange(2874) if split=="test" else np.asarray(read(BASE/"protocol.json")[stage])
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ids].astype(int)
    k = np.array([len(a) for a in meta["parts"]])[c]
    off = np.array([a[0] for a in meta["parts"]])[c]
    y = (data(split,"y")[ids]-off[:,None]).astype(np.int32)
    gt = np.bincount((np.arange(len(y))[:,None]*6+y).ravel(),minlength=len(y)*6).reshape(-1,6)
    return SimpleNamespace(c=c,k=k,y=y,legal=np.arange(6)<k[:,None],gt=gt,small=(gt>0)&(gt<=102),
                           categories=meta["categories"],n=len(y),off=off,objects=[meta["objects"][i] for i in ids])


def metrics(ev,p):
    iou,gt,found,hits = compute(ev.y,p,ev.legal)
    obj = iou.sum(1)/ev.k
    cat = np.bincount(ev.c,weights=obj)/np.bincount(ev.c)
    tp = np.rint((gt+found)*iou/(1+iou)).astype(int)
    return dict(instance=float(100*obj.mean()),category=float(100*cat.mean()),small=float(100*iou[ev.small].mean()),
                accuracy=float(100*hits.sum()/p.size),missed=int(((found==0)&ev.small).sum()),
                zero_hit=int(((iou==0)&ev.small).sum()),absent_fp=int(((gt==0)&(found>0)).sum()),
                absent_points=int(found[gt==0].sum()),small_extra=int((found-tp)[ev.small].sum()))


class Actions:
    def __init__(self,z,track,mode):
        self.region = z["region"]
        self.before = z[track+("_shape" if mode=="full" else "_closed")]
        self.after = z[track+"_geometry"]
        prefix = track+"_"+mode+"_"
        self.row,self.col,x,scale = [z[prefix+k] for k in ("row","patch","x","scale")]
        self.values = {key:estimate(x,scale,key) for key in LOSSES}
        for v in self.values.values():
            assert np.isfinite(v).all()
        assert np.array_equal(self.apply(np.ones(len(x),bool)),self.after)

    def apply(self,accept):
        allowed = np.zeros((len(self.before),33),bool)
        allowed[self.row,self.col] = accept
        mask = np.take_along_axis(allowed,self.region,1)
        return np.where(mask,self.after,self.before)

    def decisions(self,loss,cut):
        return self.values[loss].mean(0)>cut

    def targets(self,ev):
        # Diagnostics only, never consulted by apply() or the network.
        out = np.empty((ev.n,32),np.float32)
        for j in range(0,ev.n,96):
            sl = slice(j,j+96)
            out[sl] = gain(*[torch.as_tensor(v[sl]).long() for v in
                              (self.before,self.after,self.region,ev.y,ev.k)]).numpy()
        return out[self.row,self.col]*100


def tune():
    if LOCKED.exists():
        raise FileExistsError("Selection frozen")
    ev = context("tune")
    grid,selection,controls = [],{},{}
    with dataset("tune") as z,np.load(BANK/"tune_consensus.npz") as past:
        for track in TRACKS:
            ref = metrics(ev,past["half_"+track])
            controls[track] = ref
            for mode in MODES:
                a = Actions(z,track,mode)
                rows = []
                for loss in LOSSES:
                    for cut in CUTS:
                        use = a.decisions(loss,cut)
                        r = metrics(ev,a.apply(use))
                        guard = (r["missed"]<=ref["missed"] and r["zero_hit"]<=ref["zero_hit"]
                                 and r["absent_fp"]<=ref["absent_fp"])
                        row = dict(track=track,mode=mode,loss=loss,cut=cut,accepted=int(use.sum()),
                                   total=len(use),guard=guard,**r)
                        rows.append(row)
                grid.extend(rows)
                # Minimize regressions in misses, zero hits and hallucinated labels.
                # Rank remaining ties by actual whole-object IoU after all decisions.
                def rank(r):
                    penalty = sum(max(0,r[k]-ref[k]) for k in ("missed","zero_hit","absent_fp"))
                    return (penalty,-r["instance"],-r["small"],abs(r["cut"]))
                best = min(rows,key=rank)
                selection[track+"_"+mode] = best
                print(track,mode,best,flush=True)
    write("grid.csv",grid)
    dump(LOCKED,dict(previous=fingerprint(),trained=sha(TRAINED),choices=selection,controls=controls,
                     grid=sha(ROOT/"grid.csv")))


def report(stage):
    plan = read(LOCKED)
    assert plan["previous"]==fingerprint() and plan["trained"]==sha(TRAINED)
    ev = context(stage)
    scores,pairs,categories,details,diagnostics,seed_rows = [],[],[],[],[],[]
    predictions = {}
    with dataset(stage) as z,np.load(PREV/"cache"/(stage+".npz")) as prior:
        for track in TRACKS:
            preds = {k:prior[track+"_"+k] for k in ("shape","direct","closed","whole4","local4",
                                                    "local2_prior","local4_prior")}
            assert np.array_equal(preds["direct"],z[track+"_geometry"])
            for mode in MODES:
                a = Actions(z,track,mode)
                cfg = plan["choices"][track+"_"+mode]
                use = a.decisions(cfg["loss"],cfg["cut"])
                preds[mode] = a.apply(use)
                for loss in LOSSES:
                    preds[mode+"_"+loss+"_zero"] = a.apply(a.decisions(loss,0.))
                # Recompute aggregate metrics for individual trained seeds at the same cutoff.
                for seed,arr in zip(read(TRAINED)["seeds"],a.values[cfg["loss"]]):
                    seed_rows.append(dict(track=track,method=mode,seed=seed,
                                          **metrics(ev,a.apply(arr>cfg["cut"]))))
                target = a.targets(ev)
                est = a.values[cfg["loss"]].mean(0)
                diagnostics.append(dict(track=track,mode=mode,total=len(target),accepted=int(use.sum()),
                           positive=int((target>0).sum()),negative=int((target<0).sum()),
                           accepted_positive=int((use&(target>0)).sum()),accepted_negative=int((use&(target<0)).sum()),
                           rejected_positive=int((~use&(target>0)).sum()),mae_pp=np.abs(target-est).mean(),
                           zero_predictor_mae_pp=np.abs(target).mean(),
                           correlation=np.corrcoef(target,est)[0,1] if len(target)>1 else 0))
                np.savez_compressed(CACHE/f"{stage}_{track}_{mode}_actions.npz",row=a.row,patch=a.col,
                                    estimate_pp=est,realized_single_pp=target,accepted=use)
            tables = {}
            for name,p in preds.items():
                assert np.all((z["region"]<32)|(p==preds["shape"]))
                predictions[track+"_"+name] = p
                scores.append(dict(track=track,method=name,**metrics(ev,p)))
                tables[name] = counts(ev,p)
                values,found,iou = tables[name]
                for i,cat in enumerate(ev.categories):
                    mask = ev.c==i
                    small = ev.small[mask]
                    categories.append(dict(track=track,method=name,category=cat,n=int(mask.sum()),
                                instance=100*values[mask,0].mean(),small_n=small.sum(),
                                small=100*iou[mask][small].mean() if small.any() else "",
                                missed=((found[mask]==0)&small).sum(),zero_hit=((iou[mask]==0)&small).sum(),
                                absent_fp=((found[mask]>0)&(ev.gt[mask]==0)).sum()))
            alt = "local2_prior" if track=="joint" else "local4_prior"
            for mode in MODES:
                for ref in ("whole4","local4",alt):
                    a,b = tables[ref],tables[mode]
                    pairs.append(dict(track=track,method=mode,reference=ref,
                             **compare(ev,preds[ref],preds[mode],a,b),
                             absent_removed=((ev.gt==0)&(a[1]>0)&(b[1]==0)).sum(),
                             absent_created=((ev.gt==0)&(a[1]==0)&(b[1]>0)).sum()))
            if stage=="test":
                for i,j in zip(*np.nonzero(ev.small|((ev.gt==0)&ev.legal))):
                    oid,cat = ev.objects[i]
                    item = dict(track=track,id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
                    for key in ("whole4","local4","local2_prior","local4_prior","full","novel"):
                        item[key+"_n"] = tables[key][1][i,j]
                        item[key+"_hit"] = int(((ev.y[i]==j)&(preds[key][i]==j)).sum())
                        item[key+"_iou"] = tables[key][2][i,j]
                    details.append(item)
            print(stage,track,"complete",flush=True)
    for suffix,rows in [("",scores),("_paired",pairs),("_categories",categories),("_gains",diagnostics),
                        ("_seeds",seed_rows),("_parts",details)]:
        if rows:
            write(stage+suffix+".csv",rows)
    np.savez_compressed(CACHE/(stage+"_predictions.npz"),**predictions)
    assert fingerprint()==plan["previous"]


if __name__=="__main__":
    setup()
    stage = sys.argv[1]
    if stage=="tune":
        tune()
    elif stage in ("review","test"):
        report(stage)
    else:
        raise ValueError(stage)
