"""Replay saved choices and independently recompute gains, metrics, and hashes."""
import csv
import numpy as np
from propose_labels import HERE,OLD,WEIGHTS,CACHE,TRACKS,read,sha,audit,dump,MODEL
from actions import load_fields
from fit_choice import FIT,actions
from evaluate_choices import PLAN
from verify_gain import part_scores,truth


def check_targets():
    fields = load_fields("train")
    _,k,y = truth("train")
    rng = np.random.default_rng(456)
    checked = 0
    with actions("train") as z:
        for t in TRACKS:
            idx = z[t+"_index"]
            target = z[t+"_gain"]
            for option in range(1,6):
                subset = rng.choice(np.flatnonzero(idx[:,2]==option),256,replace=False)
                i,j,a = idx[subset].T
                before = fields[t+"shape"][i]
                slots = fields["slots"][i]
                local = (slots//8)==j[:,None]
                out = fields["out"][i,j]
                if option==1:
                    pred = fields[t+"geometry"][i]
                elif option==2:
                    pred = np.take_along_axis(out.argmax(2),slots%8,axis=1)
                else:
                    salience = .7*out.max(1)+.3*out.mean(1)
                    order = np.argsort(-salience,axis=1,kind="stable")
                    lab = order[:,option-3]
                    support = out[np.arange(len(i)),:,lab]
                    mask = support>=.6*support.max(1,keepdims=True)
                    local &= np.take_along_axis(mask,slots%8,1)
                    pred = lab[:,None]
                after = np.where(local,pred,before)
                assert (before!=after).any(1).all()
                delta = (part_scores(y[i],after)[0]-part_scores(y[i],before)[0]).sum(1)/k[i]
                np.testing.assert_allclose(delta,target[subset],atol=1e-7)
                checked += len(i)
    return checked


def check_stage(stage):
    c,k,y = truth(stage)
    with (HERE/(stage+".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as pred,np.load(
            OLD/"cache"/(stage+"_predictions.npz")) as ref:
        region = z["region"]
        assert len(pred.files)==len(rows)
        for t in TRACKS:
            cfg = read(PLAN)["chosen"][t]
            with np.load(CACHE/f"{stage}_{t}_choices.npz") as decisions:
                opts = z[t+"_options"]
                assert (opts<k[:,None,None]).all()
                ranked = np.full((len(y),33,6),-np.inf,dtype=np.float32)
                ranked[:,:,0] = 0
                i,j,a = decisions["index"].T
                ranked[i,j,a] = decisions["mean"]-cfg["penalty"]*decisions["sd"]-cfg["cut"]
                assert np.array_equal(ranked.argmax(2),decisions["choice"])
                for key,limit in (("one",1),("two",2),("multi",5)):
                    choice = ranked[:,:,:limit+1].argmax(2)
                    codes = np.take_along_axis(choice,region,1)
                    result = opts[:,0].copy()
                    for m in range(1,limit+1):
                        use = codes==m
                        result[use] = opts[:,m][use]
                    assert np.array_equal(result,pred[t+"_"+key])
        for r in rows:
            t,name = r["track"],r["method"]
            key = t+"_"+name
            p = pred[key]
            assert np.all((p<k[:,None])&((region<32)|(p==ref[t+"_shape"])))
            if key in ref.files:
                assert np.array_equal(p,ref[key])
            iou,gt,found,hit = part_scores(y,p)
            obj = 1-(1-iou).sum(1)/k
            small = (gt>0)&(gt<=102)
            result = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                          small=100*iou[small].mean(),accuracy=100*(p==y).mean(),
                          missed=(small&(found==0)).sum(),zero_hit=(small&(hit==0)).sum(),
                          absent_fp=((gt==0)&(found>0)).sum(),absent_points=found[gt==0].sum(),
                          small_extra=(found-hit)[small].sum())
            assert all(abs(float(r[key])-v)<1e-8 for key,v in result.items()),key
    print(stage,len(rows),"OK",flush=True)
    return dict(objects=len(y),small=int(small.sum()),variants=len(rows))


def check_weights():
    state = audit()
    assert state==read(FIT)["prior"]==read(MODEL)["prior"]
    assert read(FIT)["proposal"]==sha(MODEL)
    assert read(MODEL)["split"]==sha(CACHE/"fold.npy")
    hashes = {**read(MODEL)["weights"],**read(FIT)["weights"]}
    assert all(sha(WEIGHTS/name)==digest for name,digest in hashes.items())
    return dict(previous=state,new=hashes)


if __name__=="__main__":
    checked = check_targets()
    print("checked targets",checked,flush=True)
    state = check_weights()
    assert read(PLAN)["trained"]==sha(FIT) and read(PLAN)["grid"]==sha(HERE/"grid.csv")
    dump(HERE/"verified.json",dict(**state,targets=checked,review=check_stage("review"),
                                   test=check_stage("test"),selection=sha(PLAN)))
