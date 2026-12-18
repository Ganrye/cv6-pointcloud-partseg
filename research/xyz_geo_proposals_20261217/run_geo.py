"""Frozen paired comparisons. No fitting, threshold selection or checkpoint writes."""
import sys
import torch
import numpy as np
from geometry import PREV,BANK,MODES,setup,read,original
from study_geo import create,field,evidence,fuse,coverage,TRACKS,LOCK,write,metrics
from evaluate_spatial import compare,evidence as counts


@torch.no_grad()
def main(stage):
    if stage not in ("review","test"):
        raise ValueError(stage)
    setup()
    plan = read(LOCK)
    assert plan["original"]==original() and plan["training"]==read(BANK/"trained.json")
    old,prob,patches,votes = create(stage)
    ev = old.ev
    fields = {m:field(patches[m],votes[m],old.inverse) for m in MODES}
    write(stage+"_coverage.csv",coverage(ev,old,prob,fields))
    with np.load(PREV/"cache"/f"fused_{stage}_labels.npz") as z:
        preds = {k:z[k] for k in ("no_presence","hard","guarded","balanced","shape_joint","shape_iou")}
    for track,base in prob.items():
        cfg = plan["choices"][track]["primary"]
        for m in MODES:
            signals = evidence(base,fields[m])
            z = fuse(base,signals,cfg["weight"],cfg["boost"])
            assert torch.allclose(z.sum(-1),torch.ones_like(z[...,0]),atol=1.e-5)
            pred = z.argmax(-1).cpu().numpy().astype("uint8")
            assert np.all((pred==preds["shape_"+track])|signals["mask"].cpu().numpy())
            assert np.all(pred<ev.k[:,None])
            preds[m+"_"+track] = pred
            del z,signals

    scores,cats,paired,parts = [],[],[],{}
    for name,pred in preds.items():
        scores.append(dict(method=name,**metrics(ev,pred)))
        print(stage,name,*(round(v,4) for v in list(scores[-1].values())[1:]),flush=True)
        parts[name] = counts(ev,pred)
        values,found,iou = parts[name]
        for k,cat in enumerate(ev.categories):
            use = ev.c==k
            mask = ev.small[use]
            cats.append(dict(method=name,category=cat,n=use.sum(),instance=100*values[use,0].mean(),
                             small_n=mask.sum(),small_iou=100*iou[use][mask].mean() if mask.any() else "",
                             missed=((found[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                             absent_fp=((found[use]>0)&(ev.gt[use]==0)).sum()))
    for track in TRACKS:
        name = "geometry_"+track
        for ref in ["shape_"+track,"uniform_"+track,"random_"+track,"hard","balanced"]:
            paired.append(dict(method=name,reference=ref,
                         **compare(ev,preds[ref],preds[name],parts[ref],parts[name])))
    write(stage+".csv",scores)
    write(stage+"_categories.csv",cats)
    write(stage+"_paired.csv",paired)
    np.savez_compressed(BANK/(stage+"_labels.npz"),**preds)
    if stage=="test":
        rows = []
        for i,j in zip(*np.nonzero(ev.small)):
            oid,cat = ev.meta["objects"][i]
            item = dict(id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
            for m,(_,_,mask) in fields.items():
                item[m+"_covered"] = int((mask[i].cpu().numpy()&(ev.y[i]==j)).sum())
            for name,(_,found,iou) in parts.items():
                item[name+"_n"] = found[i,j]
                item[name+"_iou"] = iou[i,j]
            rows.append(item)
        assert len(rows)==681
        write("test_small_parts.csv",rows)
    assert original()==plan["original"]


if __name__=="__main__":
    main(sys.argv[1])
