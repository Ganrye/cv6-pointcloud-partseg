"""Check training supervision, replay the two-head policy and recount final labels."""
import csv
import numpy as np
from dual import ROOT,CACHE,WEIGHTS,PRIOR,TRACKS,SEEDS,FIT,read,sha,dump,state,actions,load_fields
from verify_gain import truth,part_scores
from policy import LOCK


def verify_supervision():
    fields = load_fields("train")
    _,k,y = truth("train")
    rng = np.random.default_rng(20261218)
    n = 0
    with actions("train") as z,np.load(CACHE/"net_points.npz") as saved:
        for t in TRACKS:
            idx = z[t+"_index"]
            target = z[t+"_gain"]
            for a in range(1,6):
                sample = rng.choice(np.flatnonzero(idx[:,2]==a),256,replace=False)
                i,j,_ = idx[sample].T
                b = fields[t+"shape"][i]
                slots = fields["slots"][i]
                local = slots//8==j[:,None]
                out = fields["out"][i,j]
                if a==1:
                    action = fields[t+"geometry"][i]
                elif a==2:
                    action = np.take_along_axis(out.argmax(2),slots%8,1)
                else:
                    salience = .7*out.max(1)+.3*out.mean(1)
                    part = np.argsort(-salience,kind="stable",axis=1)[:,a-3]
                    support = out[np.arange(len(i)),:,part]
                    local &= np.take_along_axis(support>=.6*support.max(1,keepdims=True),slots%8,1)
                    action = part[:,None]
                p = np.where(local,action,b)
                delta = (p==y[i]).sum(1)-(b==y[i]).sum(1)
                assert np.array_equal(delta,saved[t][sample])
                exact = (part_scores(y[i],p)[0]-part_scores(y[i],b)[0]).sum(1)/k[i]
                np.testing.assert_allclose(target[sample],exact,atol=1e-7)
                n += len(i)
    return n


def check(stage):
    c,k,y = truth(stage)
    with (ROOT/(stage+".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as pred,np.load(
            PRIOR/"cache"/(stage+"_predictions.npz")) as prev:
        assert len(rows)==len(pred.files)
        region = z["region"]
        for t in TRACKS:
            cfg = read(LOCK)["selected"][t]
            old = read(PRIOR/"selection.json")["chosen"][t]
            with np.load(CACHE/f"{stage}_{t}_decisions.npz") as s:
                options = z[t+"_options"]
                assert np.array_equal(s["idx"],z[t+"_index"])
                i,j,a = s["idx"].T
                votes = np.full((len(y),33,6),-np.inf,dtype=np.float32)
                votes[:,:,0] = 0
                prob = s["prob"]
                valid = prob>=np.where(a<3,cfg["common"],cfg["ranked"])
                score = s["mean"]-old["penalty"]*s["sd"]-old["cut"]
                votes[i[valid],j[valid],a[valid]] = score[valid]
                selected = votes.argmax(2)
                assert np.array_equal(s["dual"],selected)
                for m in ("old_multi","old_two","reg_only","class_only","both50","old_filtered","dual_two","dual"):
                    which = np.take_along_axis(s[m],region,1)
                    result = options[:,0].copy()
                    for opt in range(1,6):
                        mask = which==opt
                        result[mask] = options[:,opt][mask]
                    assert np.array_equal(result,pred[t+"_"+m])
        for row in rows:
            t,m = row["track"],row["method"]
            p = pred[t+"_"+m]
            assert np.all((p<k[:,None])&((region<32)|(p==prev[t+"_shape"])))
            if m in ("old_multi","old_two","whole4","full","full_scaled_zero"):
                assert np.array_equal(p,prev[t+"_"+m.removeprefix("old_")])
            iou,gt,found,hit = part_scores(y,p)
            obj = 1-(1-iou).sum(1)/k
            small = (gt>0)&(gt<=102)
            result = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                          small=100*iou[small].mean(),accuracy=100*(p==y).mean(),
                          missed=(small&(found==0)).sum(),zero_hit=(small&(hit==0)).sum(),
                          absent_fp=((gt==0)&(found>0)).sum(),absent_points=found[gt==0].sum(),
                          small_extra=(found-hit)[small].sum())
            assert all(abs(float(row[key])-v)<1e-8 for key,v in result.items()),m
    print(stage,len(rows),"OK",flush=True)
    return dict(objects=len(y),small=int(small.sum()),variants=len(rows))


if __name__=="__main__":
    prev = state()
    assert prev==read(LOCK)["previous"]==read(FIT)["prior"]
    assert sha(FIT)==read(LOCK)["training"] and sha(ROOT/"grid.csv")==read(LOCK)["grid"]
    assert sha(CACHE/"net_points.npz")==read(FIT)["labels"]
    assert all(sha(WEIGHTS/k)==v for k,v in read(FIT)["weights"].items())
    n = verify_supervision()
    print("dual targets",n,"OK",flush=True)
    result = dict(targets=n,review=check("review"),test=check("test"),previous=prev,
                  weights=read(FIT)["weights"],selection=sha(LOCK))
    assert state()==prev
    dump(ROOT/"verified.json",result)
