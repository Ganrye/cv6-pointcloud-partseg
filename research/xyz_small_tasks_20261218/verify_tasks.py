"""Direct recount of training samples and merged predictions independent of scatter code."""
import csv
import numpy as np
import torch
from targets import ROOT,CACHE,PREV,TRACKS,load_fields,actions,alternatives,truth,sha,dump,read
from select_tasks import LOCK,locked,Study
from verify_gain import part_scores
from train import FIT


def check_train():
    assert sha(CACHE/"train_labels.npz")==read(ROOT/"labels.json")["sha"]
    c,k,y = truth("train")
    rng = np.random.default_rng(1473)
    f = load_fields("train")
    total = 0
    with actions("train") as z,np.load(CACHE/"train_labels.npz") as lab:
        for t in TRACKS:
            labels = lab[t]
            ids = np.unique(np.concatenate([rng.choice(len(labels),512,replace=False)]+[
                rng.choice(np.flatnonzero(labels[:,j]>0),256,replace=False) for j in (1,2,3)]))
            i,j,a = z[t+"_index"][ids].T
            before = f[t+"shape"][i].astype(int)
            slots = torch.as_tensor(f["slots"][i]).long()
            opts = alternatives(torch.as_tensor(f["out"][i]),slots,torch.as_tensor(k[i]),
                                torch.as_tensor(before),torch.as_tensor(f[t+"geometry"][i]).long())
            after = before.copy()
            for code,opt in enumerate(opts,1):
                mask = (slots.numpy()//8==j[:,None])&(a[:,None]==code)
                after[mask] = opt.numpy()[mask]
            old,gt,n,hit = part_scores(y[i],before)
            new,_,found,correct = part_scores(y[i],after)
            tiny = (gt>0)&(gt<=102)
            expect = np.column_stack(((new-old).sum(1)/k[i],
                    ((new-old)*tiny).sum(1)/tiny.sum(1).clip(min=1),
                    (tiny&(n==0)&(correct>0)).any(1),
                    ((gt==0)&(n==0)&(found>0)).any(1),
                    correct.sum(1)>hit.sum(1)))
            np.testing.assert_allclose(labels[ids],expect,atol=1e-7)
            total += len(ids)
    return total


def audit(stage,params):
    c,k,y = truth(stage)
    with (ROOT/(stage+".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as pred,np.load(
            PREV/"cache"/(stage+"_predictions.npz")) as prev:
        assert len(rows)==len(pred.files)==26
        for t in TRACKS:
            s = Study(z,t,k)
            for mode in ("weighted","plain"):
                out = s.predict(mode)
                cfg = params[t][mode]
                gain,tiny,rec,fp,p = out.mean(0).T
                v = (.25+.75*p)*gain-cfg["beta"]*out[:,:,0].std(0)-.025*(1-p)*s.risk
                v = v+cfg["small"]*tiny+(100./s.k)*(cfg["recovery"]*rec-cfg["fp"]*fp)
                scores = np.full((len(y),33,6),-np.inf,np.float32)
                scores[:,:,0] = 0
                scores[tuple(s.index.T)] = v
                with np.load(CACHE/f"{stage}_{t}_actions.npz") as sel:
                    assert np.array_equal(sel[mode],scores.argmax(2))
            with np.load(CACHE/f"{stage}_{t}_actions.npz") as sel:
                for row in rows:
                    if row["track"]!=t:
                        continue
                    m = row["method"]
                    key = t+"_"+m
                    p = pred[key]
                    assert np.all(p<k[:,None]) and np.all((s.region<32)|(p==s.options[:,0]))
                    if key in prev.files:
                        assert np.array_equal(p,prev[key])
                    else:
                        result = s.options[:,0].copy()
                        codes = sel[m][np.arange(len(y))[:,None],s.region]
                        for a in range(1,6):
                            mask = codes==a
                            result[mask] = s.options[:,a][mask]
                        assert np.array_equal(p,result)
                    iou,gt,found,hit = part_scores(y,p)
                    small = (gt>0)&(gt<=102)
                    obj = 1-(1-iou).sum(1)/k
                    result = dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                                  small=100*iou[small].mean(),accuracy=100*(p==y).mean(),
                                  missed=(small&(found==0)).sum(),zero_hit=(small&(hit==0)).sum(),
                                  absent_fp=((gt==0)&(found>0)).sum(),absent_points=found[gt==0].sum(),
                                  small_extra=(found-hit)[small].sum())
                    assert all(abs(float(row[key])-val)<1.e-8 for key,val in result.items()),key
    return dict(objects=len(y),small=int(small.sum()),variants=len(rows),csv=sha(ROOT/(stage+".csv")))


if __name__=="__main__":
    params = locked()
    summary = dict(train_checked=check_train(),review=audit("review",params),test=audit("test",params),
                   weights=read(FIT)["weights"],selection=sha(LOCK),previous=read(ROOT/"labels.json")["prior"]["verified"])
    assert params==locked()
    dump(ROOT/"verified.json",summary)
    print(summary)
