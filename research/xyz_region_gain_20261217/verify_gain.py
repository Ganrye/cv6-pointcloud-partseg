"""Independent CPU checks of the signed training targets and final segmentation results."""
import csv
import numpy as np
from gain_data import CACHE,ROOT,PREV,BASE,DATA,data,read,sha,dump,fingerprint,TRACKS,MODES
from gain_net import TRAINED,WEIGHTS,dataset
from assess_gain import LOCKED


def truth(stage):
    split = "val" if stage=="review" else stage
    ids = np.array(read(BASE/"protocol.json")[stage]) if split=="val" else np.arange(len(data(split,"c")))
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ids].astype(int)
    k = np.array([len(p) for p in meta["parts"]])[c]
    off = np.array([p[0] for p in meta["parts"]])[c]
    return c,k,(data(split,"y")[ids]-off[:,None]).astype(np.int16)


def count(p):
    return np.bincount((np.arange(len(p),dtype=np.int32)[:,None]*6+p).ravel(),
                       minlength=len(p)*6).reshape(len(p),6)


def part_scores(y,p):
    gt,found = count(y),count(p)
    hit = count(np.where(p==y,y,0))
    hit[:,0] -= (p!=y).sum(1)
    union = gt+found-hit
    return np.divide(hit,union,out=np.ones_like(hit,dtype=float),where=union>0),gt,found,hit


def target_check():
    _,k,y = truth("train")
    rng = np.random.default_rng(493)
    checked = 0
    with dataset("train") as z:
        region = z["region"]
        for track in TRACKS:
            direct = z[track+"_geometry"]
            for mode in MODES:
                base = z[track+("_closed" if mode=="novel" else "_shape")]
                prefix = track+"_"+mode+"_"
                target = z[prefix+"gain"]
                sl = rng.choice(len(target),min(512,len(target)),replace=False)
                i,j = z[prefix+"row"][sl],z[prefix+"patch"][sl]
                changed = np.where(region[i]==j[:,None],direct[i],base[i])
                assert np.all(np.any(base[i]!=changed,axis=1))
                after = part_scores(y[i],changed)[0]
                before = part_scores(y[i],base[i])[0]
                exact = (after-before).sum(1)/k[i]
                np.testing.assert_allclose(target[sl],exact,atol=1e-7)
                checked += len(i)
    return checked


def audit(stage):
    c,k,y = truth(stage)
    with (ROOT/(stage+".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with dataset(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as pred, np.load(
            PREV/"cache"/(stage+".npz")) as ref:
        assert len(pred.files)==len(rows)
        region = z["region"]
        for row in rows:
            t,m = row["track"],row["method"]
            key = t+"_"+m
            p = pred[key]
            assert np.all(p<k[:,None]) and np.all((region<32)|(p==ref[t+"_shape"]))
            if key in ref.files:
                assert np.array_equal(p,ref[key])
            if m in MODES:
                with np.load(CACHE/f"{stage}_{key}_actions.npz") as actions:
                    before = ref[t+("_closed" if m=="novel" else "_shape")]
                    accept = np.zeros((len(y),33),bool)
                    accept[actions["row"],actions["patch"]] = actions["accepted"]
                    merged = np.where(np.take_along_axis(accept,region,1),ref[t+"_direct"],before)
                    assert np.array_equal(p,merged)
            iou,gt,found,hit = part_scores(y,p)
            small = (gt>0)&(gt<=102)
            obj = 1-(1-iou).sum(1)/k
            result = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                          small=100*iou[small].mean(),accuracy=100*(p==y).mean(),
                          missed=(small&(found==0)).sum(),zero_hit=(small&(hit==0)).sum(),
                          absent_fp=((gt==0)&(found>0)).sum(),absent_points=found[gt==0].sum(),
                          small_extra=(found-hit)[small].sum())
            assert all(abs(float(row[key])-val)<1.e-8 for key,val in result.items()),key
    print(stage,len(rows),len(y),"OK",flush=True)
    return dict(objects=len(y),small=int(small.sum()),variants=len(rows))


if __name__=="__main__":
    state = fingerprint()
    plan = read(LOCKED)
    assert state==plan["previous"]==read(TRAINED)["previous"]==read(PREV/"verified.json")["hashes"]
    assert sha(TRAINED)==plan["trained"] and sha(ROOT/"grid.csv")==plan["grid"]
    assert all(sha(WEIGHTS/key)==val for key,val in read(TRAINED)["hashes"].items())
    checked = target_check()
    dump(ROOT/"verified.json",dict(targets_checked=checked,review=audit("review"),test=audit("test"),
                                   unchanged=state,new=read(TRAINED)["hashes"],selection=sha(LOCKED)))
