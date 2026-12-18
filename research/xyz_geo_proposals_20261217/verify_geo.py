"""Recompute metrics on CPU and check how many hits came from new regions."""
import csv
import numpy as np
import torch
from geometry import BASE,BANK,DATA,HERE,PREV,read,sha,original,data,dump,setup
from study_geo import LOCK,write,TRACKS
from spatial import Study


def entries(name):
    with (HERE/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify(stage):
    split = "val" if stage=="review" else "test"
    ix = read(BASE/"protocol.json")["review"] if stage=="review" else np.arange(2874)
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ix].astype(int)
    k = np.array([len(p) for p in meta["parts"]])[c]
    offset = np.array([p[0] for p in meta["parts"]])[c]
    y = data(split,"y")[ix]-offset[:,None]
    n = len(y)
    def count(z):
        return np.bincount((np.arange(n)[:,None]*6+z).ravel(),minlength=n*6).reshape(n,6)
    def matches(mask):
        hits = count(np.where(mask,y,0))
        hits[:,0] -= (~mask).sum(1)
        return hits
    gt = count(y)
    small = (gt>0)&(gt<=102)
    outcomes = {}
    inverse = np.load(BANK/f"{split}_inverse.npy")[ix]
    masks = {}
    for mode in ("geometry","uniform","random"):
        points = np.load(BANK/f"{split}_{mode}_idx.npy")[ix].reshape(n,256)
        assert np.all(np.diff(np.sort(points,axis=1),axis=1)>0)
        unique = np.zeros_like(y,dtype=bool)
        np.put_along_axis(unique,points,True,1)
        masks[mode] = np.take_along_axis(unique,inverse,1)
    tables = [(stage+".csv","_labels"),(stage+"_consensus.csv","_consensus")]
    with np.load(PREV/"cache"/f"fused_{stage}_labels.npz") as past:
        for file,suffix in tables:
            with np.load(BANK/(stage+suffix+".npz")) as z:
                rows = entries(file)
                assert set(z.files)=={r["method"] for r in rows}
                for r in rows:
                    name = r["method"]
                    pred = z[name]
                    if name in past.files:
                        assert np.array_equal(pred,past[name])
                    else:
                        mode,track = name.split("_")
                        assert np.all((pred==past["shape_"+track])|masks.get(mode,masks["geometry"]))
                    assert np.all((pred>=0)&(pred<k[:,None]))
                    found = count(pred)
                    right = y==pred
                    hits = matches(right)
                    union = gt+found-hits
                    iou = np.divide(hits,union,out=np.ones_like(hits,dtype=float),where=union>0)
                    obj = 1-(1-iou).sum(1)/k
                    scores = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                                  small=100*iou[small].mean(),accuracy=100*right.mean(),
                                  missed=(small&(found==0)).sum(),zero_hit=(small&(hits==0)).sum(),
                                  absent_fp=((gt==0)&(found>0)).sum())
                    assert all(abs(float(r[key])-v)<1e-8 for key,v in scores.items()),name
                    outcomes[name] = found,hits
    for r in entries(stage+"_coverage.csv"):
        if r["method"] in masks:
            hits = matches(masks[r["method"]])
            assert (small&(hits>0)).sum()==int(r["covered"])
            miss = outcomes["shape_"+r["track"]][0]==0
            assert (small&miss&(hits>0)).sum()==int(r["missed_covered"])
    if stage=="test":
        old = Study(stage,after_fusion=True)
        assert np.array_equal(old.ev.y,y)
        in_prior = torch.zeros_like(old.p,dtype=torch.bool)
        in_prior[old.i[:,None],old.idx,old.j[:,None]] = True
        prior = in_prior.cpu().numpy()[np.arange(n)[:,None],inverse,y]
        labels = matches(prior)
        new = matches(masks["geometry"])
        assert (small&(labels>0)).sum()==597 and (small&((labels+new)>0)).sum()==643
        rows = []
        for i,j in zip(*np.nonzero(small)):
            oid,cat = old.ev.meta["objects"][i]
            item = dict(id=oid,category=cat,part=offset[i]+j,gt=gt[i,j],
                        prior_target_points=labels[i,j],geometry_points=new[i,j])
            for track in TRACKS:
                for variant in ("shape","geometry","half","strict","closed"):
                    name = variant+"_"+track
                    found,hits = outcomes[name]
                    item[name+"_n"] = found[i,j]
                    item[name+"_hits"] = hits[i,j]
            rows.append(item)
        write("test_hits.csv",rows)
    print(stage,n,len(outcomes),"OK",flush=True)
    return dict(objects=n,small=int(small.sum()),variants=len(outcomes))


if __name__=="__main__":
    setup()
    plan = read(LOCK)
    assert original()==plan["original"]
    result = {stage:verify(stage) for stage in ("review","test")}
    assert original()==plan["original"]
    assert all(sha(BANK/name)==digest for name,digest in plan["training"]["weights"].items())
    dump(HERE/"verified.json",dict(original=original(),new=plan["training"]["weights"],
                                  lock_sha256=sha(LOCK),**result))
