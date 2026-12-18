"""Independent CPU recomputation from raw integer labels, including FP counts."""
import csv
import numpy as np
from admission import BASE,DATA,OUT,CACHE,BANK,PLAN,data,read,dump,sha,fingerprint


def audit(stage):
    split = "test" if stage=="test" else "val"
    ids = np.arange(2874) if split=="test" else read(BASE/"protocol.json")[stage]
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ids].astype(int)
    k = np.array([len(p) for p in meta["parts"]])[c]
    offset = np.array([p[0] for p in meta["parts"]])[c]
    y = (data(split,"y")[ids]-offset[:,None]).astype(np.int16)
    n = len(y)
    def count(z):
        return np.bincount((np.arange(n,dtype=np.int32)[:,None]*6+z).ravel(),minlength=n*6).reshape(n,6)
    gt = count(y)
    small = (gt>0)&(gt<=102)
    idx = np.load(BANK/f"{split}_geometry_idx.npy")[ids].reshape(n,256)
    inv = np.load(BANK/f"{split}_inverse.npy")[ids]
    distinct = np.zeros_like(y,dtype=bool)
    np.put_along_axis(distinct,idx,True,axis=1)
    assert (distinct.sum(1)==256).all()
    inside = np.take_along_axis(distinct,inv,axis=1)
    checked = {}
    with np.load(BANK/(stage+"_consensus.npz")) as past:
        reference = {name:past[name] for name in past.files}
    targets = {"whole4":"half","whole6":"strict","shape":"shape","direct":"geometry","closed":"closed"}
    paths = [("_presence","presence_check.py")]
    if stage!="tune":
        paths.insert(0,("","evaluate.py"))
    for suffix,source in paths:
        key = stage+suffix
        manifest = read(CACHE/(key+".json"))
        assert sha(OUT/source)==manifest["source"] and sha(PLAN)==manifest["selection"]
        with (OUT/(key+".csv")).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with np.load(CACHE/(key+".npz")) as archive:
            assert len(archive.files)==len(rows)
            for row in rows:
                track,method = row["track"],row["method"]
                name = track+"_"+method
                p = archive[name]
                base = reference["shape_"+track]
                assert np.all((p==base)|inside) and np.all(p<k[:,None])
                if method in targets:
                    assert np.array_equal(p,reference[targets[method]+"_"+track])
                if method=="local4":
                    assert np.all((p==base)|(p==reference["half_"+track]))
                if name in checked:
                    assert np.array_equal(checked[name],p)
                    continue
                checked[name] = p
                found = count(p)
                right = y==p
                hits = count(np.where(right,y,0))
                hits[:,0] -= (~right).sum(1)
                union = gt+found-hits
                iou = np.divide(hits,union,out=np.ones_like(hits,dtype=float),where=union>0)
                obj = 1-(1-iou).sum(1)/k
                result = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                              small=100*iou[small].mean(),accuracy=100*right.mean(),
                              missed=(small&(found==0)).sum(),zero_hit=(small&(hits==0)).sum(),
                              absent_fp=((gt==0)&(found>0)).sum(),absent_points=found[gt==0].sum(),
                              small_extra_points=(found-hits)[small].sum())
                assert all(abs(float(row[key])-v)<1.e-8 for key,v in result.items()),name
    print(stage,n,len(checked),"OK",flush=True)
    return dict(objects=n,small=int(small.sum()),variants=len(checked))


if __name__=="__main__":
    state = fingerprint()
    assert state==read(PLAN)["hashes"]
    checks = {stage:audit(stage) for stage in ("tune","review","test")}
    assert fingerprint()==state
    dump(OUT/"verified.json",dict(**checks,hashes=state,selection=sha(PLAN)))
