"""After-the-fact opportunity analysis only. No calibration or tuning."""
import numpy as np
from score import ROOT,OLD,CACHE,read,TRACKS,LOCK,actions,context,write,joint_score,setup
from assess_gain import counts


def main(stage):
    setup()
    ev = context(stage)
    plan = read(LOCK)
    opp,detail = [],[]
    with actions(stage) as z,np.load(CACHE/(stage+"_predictions.npz")) as pred:
        for t in TRACKS:
            cfg = plan["selected"][t]
            opt,region = z[t+"_options"],z["region"]
            with np.load(CACHE/f"{stage}_{t}_decision.npz") as archive:
                s = {key:archive[key] for key in archive.files}
                i,j,a = s["index"].T
                score = joint_score(s["prob"],s["mean"],s["sd"],s["risk"],**cfg)
                raw = joint_score(s["raw_p"],s["mean"],s["sd"],s["risk"],**cfg)
                lookup = np.full((ev.n,33,6),-1,dtype=np.int32)
                lookup[i,j,a] = np.arange(len(i))
                fixed,adaptive = s["fixed"],s["adaptive"]
                _,nb,ib = counts(ev,pred[t+"_fixed"])
                _,na,ia = counts(ev,pred[t+"_adaptive"])
                mask = ev.small&((nb==0)|(na==0))
                tally = dict(reachable=0,mean_positive=0,after_sd=0,after_risk=0,actual_hit=0)
                for r,b in zip(*np.nonzero(mask)):
                    # For each GT point check all actions, including preserving
                    # the original label, and use only real scored changes.
                    where = np.flatnonzero(ev.y[r]==b)
                    hits = opt[r][:,where]==b
                    ids = np.unique(lookup[r,region[r,where][:,None],np.arange(6)][hits.T])
                    ids = ids[ids>=0]
                    preserve = bool(hits[0].any())
                    if nb[r,b]==0:
                        tally["reachable"] += int(preserve or len(ids)>0)
                        tally["mean_positive"] += int(preserve or np.any(s["mean"][ids]>0))
                        tally["after_sd"] += int(preserve or np.any((score+cfg["lam"]*(1-s["prob"])*s["risk"])[ids]>0))
                        tally["after_risk"] += int(preserve or np.any(score[ids]>0))
                        tally["actual_hit"] += int(ia[r,b]>0)
                    if (nb[r,b]>0)==(na[r,b]>0):
                        continue
                    oid,cat = ev.objects[r]
                    for q in ids:
                        if fixed[r,j[q]]!=a[q] and adaptive[r,j[q]]!=a[q]:
                            continue
                        detail.append(dict(track=t,id=oid,category=cat,part=ev.off[r]+b,gt=ev.gt[r,b],
                                  region=j[q],option=a[q],fixed_points=nb[r,b],adaptive_points=na[r,b],
                                  original_p=s["raw_p"][q],calibrated_p=s["prob"][q],mean=s["mean"][q],sd=s["sd"][q],
                                  weighted_gain=s["prob"][q]**cfg["alpha"]*s["mean"][q],
                                  uncertainty=cfg["beta"]*s["sd"][q],
                                  risk_cost=cfg["lam"]*(1-s["prob"][q])*s["risk"][q],
                                  raw_score=raw[q],score=score[q],chosen=adaptive[r,j[q]]))
                opp.append(dict(track=t,missed=int((ev.small&(nb==0)).sum()),**tally))
    write(stage+"_opportunity.csv",opp)
    if detail:
        write(stage+"_changed_scores.csv",detail)
    print(stage,opp,flush=True)


if __name__=="__main__":
    main("review")
    main("test")
