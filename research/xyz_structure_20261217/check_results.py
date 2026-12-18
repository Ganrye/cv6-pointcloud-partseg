"""Independently check object/part counts, reference hashes and weights."""
import csv
from inputs import HERE,BASE,CACHE,SOFT,DATA,read,data,sha,check,dump
import numpy as np


def verify(stage,prefix=""):
    split = "val" if stage=="review" else "test"
    ix = read(BASE/"protocol.json")["review"] if stage=="review" else np.arange(2874)
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ix].astype(int)
    k = np.array([len(p) for p in meta["parts"]])[c]
    y = data(split,"y")[ix]-np.array([p[0] for p in meta["parts"]])[c,None]
    n = len(y)
    def count(z):
        return np.bincount((np.arange(n)[:,None]*6+z).ravel(),minlength=n*6).reshape(n,6)
    gt = count(y)
    small = (gt>0)&(gt<=102)
    with (HERE/(prefix+stage+".csv")).open(encoding="utf-8-sig") as f:
        table = {r["method"]:r for r in csv.DictReader(f)}
    with np.load(CACHE/(prefix+stage+"_labels.npz")) as z,np.load(SOFT/"cache"/(stage+".npz")) as past:
        assert set(z.files)==set(table)
        for name,r in table.items():
            pred = z[name]
            if name in past.files:
                assert np.array_equal(pred,past[name])
            assert (pred<k[:,None]).all()
            found = count(pred)
            right = y==pred
            hits = count(np.where(right,y,0))
            hits[:,0] -= (~right).sum(1)
            union = gt+found-hits
            iou = np.divide(hits,union,out=np.ones_like(hits,dtype=float),where=union>0)
            obj = 1-(1-iou).sum(1)/k
            scores = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                          small=100*iou[small].mean(),accuracy=100*right.mean(),
                          missed=(small&(found==0)).sum(),zero_hit=(small&(hits==0)).sum(),
                          absent_fp=((gt==0)&(found>0)).sum())
            assert all(abs(float(r[key])-v)<1e-8 for key,v in scores.items()),name
    print(stage,len(table),n,"OK")
    return dict(objects=n,small=int(small.sum()),models=len(table))


if __name__=="__main__":
    plan = read(HERE/"selection.json")
    assert read(CACHE/"inputs.json")["hashes"]==plan["hashes"]==check()
    assert all(sha(CACHE/key)==s for key,s in plan["models"].items())
    dump(HERE/"verified.json",dict(verified_hashes=plan["hashes"],new_models=plan["models"],
                                  review=verify("review"),test=verify("test"),
                                  fused_review=verify("review","fused_"),fused_test=verify("test","fused_")))
