"""Independent CPU replay of scores, candidate choices and pooled counts."""
import csv
import numpy as np
from score import (ROOT,CACHE,OLD,TRACKS,actions,check,read,sha,dump,LOCK,
                   folds,context,setup,FOLDS)
from verify_gain import truth,part_scores


def recompute(p,idx,w):
    slope,bias = np.asarray(w)[idx[:,2]-1].T
    q = np.clip(p.astype(float),1.e-6,1-1.e-6)
    return 1/(1+np.exp(-(slope*np.log(q/(1-q))+bias)))


def verify_folds(plan):
    ev = context("tune")
    fold = np.load(CACHE/"fold.npy")
    assert len(fold)==930 and np.array_equal(fold,folds(ev.c))
    with actions("tune") as z:
        for t in TRACKS:
            with np.load(CACHE/f"{t}_oof.npz") as s:
                index,p,q = s["index"],s["raw"],s["prob"]
                assert np.array_equal(index,z[t+"_index"])
                for f in range(FOLDS):
                    use = fold[index[:,0]]==f
                    expect = recompute(p[use],index[use],plan["params"][t]["oof"][f])
                    np.testing.assert_allclose(q[use],expect,atol=1e-9)
                i,j,a = index.T
                opts = z[t+"_options"]
                # Fully vectorized by action, then grouped into patches.
                r = z["region"]
                bins = r.astype(np.int32)+33*np.arange(ev.n)[:,None]
                for code in range(1,6):
                    delta = (opts[:,code]==ev.y).astype(int)-(opts[:,0]==ev.y).astype(int)
                    net = np.bincount(bins.ravel(),weights=delta.ravel(),minlength=ev.n*33).reshape(ev.n,33)
                    mask = a==code
                    assert np.array_equal(net[i[mask],j[mask]]>0,s["y"][mask])


def verify(stage,plan):
    c,k,y = truth(stage)
    def read_rows(suffix):
        with (ROOT/(stage+suffix+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    rows = read_rows("")+[dict(r,method="sensitivity") for r in read_rows("_sensitivity")]
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as pred,np.load(
            OLD/"cache"/(stage+"_predictions.npz")) as prev,np.load(CACHE/(stage+"_sensitivity.npz")) as alt:
        region = z["region"]
        assert len(pred.files)+len(alt.files)==len(rows)
        for t in TRACKS:
            cfg = plan["selected"][t]
            with np.load(CACHE/f"{stage}_{t}_decision.npz") as s:
                index = s["index"]
                assert np.array_equal(index,z[t+"_index"])
                p = recompute(s["raw_p"],index,plan["params"][t]["rank"])
                np.testing.assert_allclose(p,s["prob"],atol=1.e-9)
                x = z[t+"_x"]
                risk = z[t+"_bound"]*100*(.05+.25*(1-x[:,-2])+.70*x[:,4])
                np.testing.assert_allclose(s["risk"],risk)
                opts = z[t+"_options"]
                for method in ("adaptive","sensitivity"):
                    value = p**cfg["alpha"]*s["mean"]-cfg["beta"]*s["sd"]
                    if method=="sensitivity":
                        value = p**cfg["alpha"]*(s["mean"]-cfg["beta"]*s["sd"])
                    value -= cfg["lam"]*(1-p)*risk
                    score = np.full((len(c),33,6),-np.inf,dtype=np.float32)
                    score[:,:,0] = 0.
                    score[tuple(index.T)] = value
                    choice = score.argmax(2)
                    if method=="adaptive":
                        assert np.array_equal(choice,s[method])
                    codes = np.take_along_axis(choice,region,1)
                    result = opts[:,0].copy()
                    for code in range(1,6):
                        m = codes==code
                        result[m] = opts[:,code][m]
                    target = alt[t] if method=="sensitivity" else pred[t+"_adaptive"]
                    assert np.array_equal(target,result)
        for row in rows:
            t,m = row["track"],row["method"]
            p = alt[t] if m=="sensitivity" else pred[t+"_"+m]
            assert np.all((p<k[:,None])&((region<32)|(p==prev[t+"_dual"])))
            if m in ("fixed","old_two","old_multi","dual_two","whole4"):
                assert np.array_equal(p,prev[t+"_"+("dual" if m=="fixed" else m)])
            iou,gt,n,hit = part_scores(y,p)
            small = (gt>0)&(gt<=102)
            obj = 1-(1-iou).sum(1)/k
            scores = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                          small=100*iou[small].mean(),accuracy=100*(p==y).mean(),missed=(small&(n==0)).sum(),
                          zero_hit=(small&(hit==0)).sum(),absent_fp=((gt==0)&(n>0)).sum(),
                          absent_points=n[gt==0].sum(),small_extra=(n-hit)[small].sum())
            assert all(abs(float(row[key])-v)<1.e-8 for key,v in scores.items()),m
    print(stage,len(y),len(rows),"OK",flush=True)
    return dict(n=len(y),small=int(small.sum()),variants=len(rows))


if __name__=="__main__":
    setup()
    lock = read(LOCK)
    assert check()==lock["prior"] and sha(ROOT/"grid.csv")==lock["grid"]
    assert sha(CACHE/"fold.npy")==lock["fold"] and sha(ROOT/"score.py")==lock["source"]
    verify_folds(lock)
    dump(ROOT/"verified.json",dict(oof_labels_checked=True,review=verify("review",lock),
                 test=verify("test",lock),weights=check(),selection=sha(LOCK)))
