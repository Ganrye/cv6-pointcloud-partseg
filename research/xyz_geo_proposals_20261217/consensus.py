"""Exploratory follow-up after the first test. Fixed rules, no test-based grid search."""
import sys
import numpy as np
import torch
from geometry import BANK,setup,original,read
from study_geo import create,field,evidence,fuse,TRACKS,LOCK,write,metrics
from evaluate_spatial import compare,evidence as counts

# Main rule: at least half of a patch agrees with high confidence.
# Strict and closed rules quantify the cost of restricting unseen labels.
RULES = {"half":4,"strict":6,"closed":9}


def restrict(before,proposal,votes,minimum):
    present = torch.zeros_like(votes[:,0,0],dtype=torch.bool).scatter_(1,before,True)
    # Vote once per unique source, before unpacking the resampled points.
    strongest = (votes>=.8).sum(2).amax(1)
    permitted = present | (strongest>=minimum)
    return torch.where(permitted.gather(1,proposal),proposal,before)


@torch.no_grad()
def main(stage):
    setup()
    plan = read(LOCK)
    assert original()==plan["original"] and read(BANK/"trained.json")==plan["training"]
    old,prob,patches,votes = create(stage,("geometry",))
    ev = old.ev
    raw = votes["geometry"]
    features = field(patches["geometry"],raw,old.inverse)
    scores,pairs,preds,parts,cats = [],[],{},{},[]
    for track,base in prob.items():
        cfg = plan["choices"][track]["primary"]
        before = base.argmax(-1)
        proposal = fuse(base,evidence(base,features),cfg["weight"],cfg["boost"]).argmax(-1)
        ref = "shape_"+track
        variants = {"shape":before,"geometry":proposal}
        for key,minimum in RULES.items():
            variants[key] = restrict(before,proposal,raw,minimum)
        for key,p in variants.items():
            name = key+"_"+track
            assert ((p==before)|features[-1]).all()
            pred = preds[name] = p.cpu().numpy().astype("uint8")
            if key in ("shape","geometry") and stage!="tune":
                with np.load(BANK/(stage+"_labels.npz")) as z:
                    assert np.array_equal(pred,z[name])
            scores.append(dict(method=name,**metrics(ev,pred)))
            parts[name] = counts(ev,pred)
            if key in RULES and stage!="tune":
                pairs.append(dict(method=name,reference=ref,
                             **compare(ev,preds[ref],pred,parts[ref],parts[name])))
            values,found,iou = parts[name]
            for k,cat in enumerate(ev.categories):
                use = ev.c==k
                mask = ev.small[use]
                cats.append(dict(method=name,category=cat,n=use.sum(),instance=100*values[use,0].mean(),
                                 small_n=mask.sum(),small_iou=100*iou[use][mask].mean() if mask.any() else "",
                                 missed=((found[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                                 absent_fp=((found[use]>0)&(ev.gt[use]==0)).sum()))
    write(stage+"_consensus.csv",scores)
    write(stage+"_consensus_categories.csv",cats)
    if pairs:
        write(stage+"_consensus_paired.csv",pairs)
    np.savez_compressed(BANK/(stage+"_consensus.npz"),**preds)
    assert original()==plan["original"]
    print(stage,"done",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
