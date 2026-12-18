"""Post-hoc head swap. Reuse the weighted model's locked scoring coefficients."""
import numpy as np
from targets import TRACKS,actions,write,CACHE
from select_tasks import Study,locked,metrics,context
from assess_gain import counts,compare
from evaluate_tasks import labels
from verify_gain import part_scores


def opportunities(s,t,ev,raw,fixed,estimates,policies):
    """Check true and predicted gains for actions able to hit a missed part."""
    truth = labels(s,ev)
    lookup = np.full((ev.n,33,6),-1,dtype=np.int32)
    lookup[tuple(s.index.T)] = np.arange(len(s.index))
    rows = []
    for ref,base in (("fixed",fixed),("raw",raw)):
        missed = ev.small&(counts(ev,base)[1]==0)
        ids = []
        for r,b in zip(*np.nonzero(missed)):
            where = np.flatnonzero(ev.y[r]==b)
            hits = s.options[r][:,where]==b
            idx = np.unique(lookup[r,s.region[r,where][:,None],np.arange(6)][hits.T])
            ids.append((r,b,idx[idx>=0],bool(hits[0].any())))
        for mode,out in estimates.items():
            p = out.mean(0)
            pred = policies[mode]
            row = dict(track=t,reference=ref,method=mode,missed=len(ids),preserve=0,reachable=0,
                       true_positive_gain=0,positive_gain_pred=0,positive_tiny_pred=0,actual_hit=0)
            for r,b,idx,keep in ids:
                row["preserve"] += int(keep)
                row["reachable"] += int(len(idx)>0)
                row["true_positive_gain"] += int((truth[idx,0]>0).any())
                row["positive_gain_pred"] += int((p[idx,0]>0).any())
                row["positive_tiny_pred"] += int((p[idx,1]>0).any())
                row["actual_hit"] += int(((ev.y[r]==b)&(pred[r]==b)).any())
            rows.append(row)
    return rows


def run(stage):
    params = locked()
    ev = context(stage)
    rows,pairs,opps,archive = [],[],[],{}
    with actions(stage) as z,np.load(CACHE/f"{stage}_predictions.npz") as prev:
        for t in TRACKS:
            s = Study(z,t,ev.k)
            w = s.predict("weighted")
            plain = s.predict("plain")
            mix = plain.copy()
            mix[:,:,1:3] = w[:,:,1:3]
            cfg = params[t]["weighted"]
            out = {"weighted":w,"plain_same":plain,"mixed":mix}
            preds = {key:s.choose(s.score(v,cfg))[0] for key,v in out.items()}
            for key in ("weighted","plain_same"):
                assert np.array_equal(preds[key],prev[t+"_"+key])
            mixed = preds["mixed"]
            archive[t] = mixed
            scores = metrics(ev,mixed)
            iou,gt,n,hit = part_scores(ev.y,mixed)
            obj = 1-(1-iou).sum(1)/ev.k
            direct = [obj.mean(),np.mean([obj[ev.c==i].mean() for i in range(16)]),
                      iou[ev.small].mean(),(mixed==ev.y).mean()]
            np.testing.assert_allclose(100*np.array(direct),[scores[k] for k in
                                       ("instance","category","small","accuracy")],atol=1e-9)
            assert scores["missed"]==((n==0)&ev.small).sum()
            assert scores["absent_fp"]==((n>0)&(gt==0)).sum()
            rows.append(dict(track=t,**scores))
            print(stage,t,scores,flush=True)
            for ref in ("raw","plain_same","weighted","fixed"):
                a = prev[t+"_"+ref]
                b = counts(ev,a)
                for name in (("mixed","plain_same") if ref=="raw" else ("mixed",)):
                    p = preds[name]
                    h = counts(ev,p)
                    pairs.append(dict(track=t,method=name,reference=ref,**compare(ev,a,p,b,h),
                          absent_removed=((ev.gt==0)&(b[1]>0)&(h[1]==0)).sum(),
                          absent_created=((ev.gt==0)&(b[1]==0)&(h[1]>0)).sum(),
                          zero_fixed=(ev.small&(b[2]==0)&(h[2]>0)).sum(),
                          zero_created=(ev.small&(b[2]>0)&(h[2]==0)).sum()))
            opps.extend(opportunities(s,t,ev,prev[t+"_raw"],s.fixed,out,preds))
    write(stage+"_supplement.csv",rows)
    write(stage+"_supplement_paired.csv",pairs)
    write(stage+"_opportunity.csv",opps)
    np.savez_compressed(CACHE/f"{stage}_supplement.npz",**archive)
    assert locked()==params


if __name__=="__main__":
    run("review")
    run("test")
