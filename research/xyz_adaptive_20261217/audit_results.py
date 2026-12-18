"""Independent CPU confusion-matrix check and decomposition of the paired gain."""
import csv
import numpy as np
from build import HERE,CACHE,BASE,DATA,read,data,sha,audit
from study import store,PLAN
from presence import PATH
import paired


def rows(file):
    with (HERE/file).open(encoding="utf-8-sig",newline="") as f:
        return {r["method"]:r for r in csv.DictReader(f)}


def compute(y,pred,legal):
    assert y.shape==pred.shape and np.take_along_axis(legal,pred,1).all()
    code = (np.arange(len(y))[:,None]*6+y)*6+pred
    matrix = np.bincount(code.ravel(),minlength=len(y)*36).reshape(len(y),6,6)
    gt = matrix.sum(2)
    detected = matrix.sum(1)
    hits = matrix.diagonal(axis1=1,axis2=2)
    union = gt+detected-hits
    iou = np.divide(hits,union,out=np.ones_like(hits,dtype=float),where=union>0)
    return iou*legal,gt,detected,hits.sum(1)


def run(label):
    protocol = read(BASE/"protocol.json")
    split = "val" if label=="review" else "test"
    ix = protocol["review"] if split=="val" else np.arange(2874)
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ix].astype(int)
    k = np.array([len(p) for p in meta["parts"]])[c]
    offset = np.array([p[0] for p in meta["parts"]])[c,None]
    y = data(split,"y")[ix]-offset
    legal = np.arange(6)<k[:,None]
    stats = rows(label+".csv")
    stats.update(rows("guard_"+label+".csv"))
    with np.load(CACHE/(label+"_predictions.npz")) as z:
        predictions = {name:z[name] for name in z.files}
    predictions["guarded"] = np.load(CACHE/("guard_"+label+".npy"))
    old,n,n0,h0 = compute(y,predictions["previous"],legal)
    present = n>0
    small = present&(n<=102)
    results = []
    for name,pred in predictions.items():
        iou,gt,det,h = compute(y,pred,legal)
        assert np.array_equal(gt,n)
        obj = iou.sum(1)/k
        scores = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==j].mean() for j in range(16)]),
                      small=100*iou[small].mean(),accuracy=100*h.sum()/y.size,
                      absent_fp=((det>0)&~present).sum(),small_missed=((det==0)&small).sum())
        for key,value in scores.items():
            assert abs(float(stats[name][key])-value)<1e-8
        delta = iou-old
        w = 100*delta/k[:,None]/len(c)
        gained_absent = w[~present].sum()
        gained_present = w[present].sum()
        assert abs(gained_absent+gained_present-float(stats[name]["delta"]))<1e-8
        metrics = np.stack([delta.sum(1)/k,(delta*small).sum(1),small.sum(1),h-h0,np.full(len(c),2048)],1)
        ci = paired.bootstrap(metrics,c)
        results.append(dict(method=name,**scores,absent_pp=gained_absent,present_pp=gained_present,
                            present_only_mean=100*iou[present].mean(),net=int((h-h0).sum()),
                            newly_missed=int((small&(det==0)&(n0>0)).sum()),
                            recovered=int((small&(det>0)&(n0==0)).sum()),
                            **{key+"_"+tail:v[i] for key,v in ci.items() for i,tail in enumerate(("low","high"))}))
    store(label+"_decomposition.csv",results)
    if label=="test":
        paired.DEST = HERE/"guarded_paired"
        paired.DEST.mkdir(exist_ok=True)
        summary = paired.summarize(meta,c,y+offset,predictions["previous"]+offset,predictions["guarded"]+offset)
        assert abs(summary["instance_new"]-results[-1]["instance"])<1e-8
        from study import json_out
        json_out(paired.DEST/"summary.json",summary)
    print(label,"verified",len(results),"methods",len(c),"objects")


if __name__=="__main__":
    assert audit()==read(PLAN)["hashes"]==read(CACHE/"complete.json")
    assert sha(PATH)==read(PLAN)["presence"]
    tc = data("train","c")
    for split in ("train","val","test"):
        ids = np.load(CACHE/(split+".npz"))["ids"]
        assert (tc[ids]==data(split,"c")[:,None]).all()
        assert (np.diff(np.sort(ids),axis=1)>0).all()
        if split=="train":
            assert not (ids==np.arange(len(tc))[:,None]).any()
    run("review")
    run("test")
