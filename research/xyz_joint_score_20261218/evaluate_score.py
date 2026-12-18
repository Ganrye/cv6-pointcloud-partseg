"""Compare locked policies on identical XYZ proposals. No refitting."""
import sys
import numpy as np
from score import (ROOT,CACHE,OLD,LOCK,setup,actions,read,sha,check,TRACKS,OPTIONS,SEEDS,
                   Policy,calibrate,context,metrics,write,labels,calibration_report)
from evaluate_dual import diagnostic,compare,counts


def run(stage):
    assert stage in ("review","test")
    setup()
    lock = read(LOCK)
    assert lock["prior"]==check() and lock["source"]==sha(ROOT/"score.py")
    ev = context(stage)
    rows,pairs,bycat,cal,action_rows,part_rows,seeds = [],[],[],[],[],[],[]
    archive = {}
    with actions(stage) as z,np.load(OLD/"cache"/(stage+"_predictions.npz")) as prev:
        for t in TRACKS:
            policy = Policy(z,t)
            g = policy.g
            cfg = lock["selected"][t]
            params = lock["params"][t]
            p = calibrate(g.p,g.index,params["rank"])
            global_p = calibrate(g.p,g.index,params["pooled"])
            runs = dict(fixed=g.decide(**policy.fixed),
                        fixed_cal=policy.threshold(p),
                        raw=policy.decide(g.p,cfg),
                        pooled=policy.decide(global_p,cfg),
                        no_risk=policy.decide(p,dict(cfg,lam=0.)),
                        two=policy.decide(p,cfg,limit=2),
                        adaptive=policy.decide(p,cfg))
            assert np.array_equal(runs["fixed"][0],prev[t+"_dual"])
            preds = {name:item[0] for name,item in runs.items()}
            choices = {name:item[1] for name,item in runs.items()}
            for name in ("old_two","old_multi","dual_two","whole4"):
                preds[name] = prev[t+"_"+name]
            np.savez_compressed(CACHE/f"{stage}_{t}_decision.npz",prob=p,raw_p=g.p,global_p=global_p,
                                index=g.index,mean=policy.base,sd=policy.sd,risk=policy.risk,**choices)
            for s,seed in enumerate(SEEDS):
                single = calibrate(g.prob[s],g.index,params["rank"])
                out,_ = policy.decide(single,cfg,seed=s)
                seeds.append(dict(track=t,seed=seed,**metrics(ev,out)))
            # Measurements only. The gate above never accesses GT labels.
            y = labels(g,ev)
            for name,val in (("raw",g.p),("pooled",global_p),("rank",p)):
                cal.extend(calibration_report(t,val,g.index,y,name))
            _,summary = diagnostic(ev,g,t,choices)
            action_rows.extend(summary)
            tables = {}
            for name,pred in preds.items():
                assert np.all((g.region<32)|(pred==g.options[:,0])) and np.all(pred<ev.k[:,None])
                archive[t+"_"+name] = pred
                rec = dict(track=t,method=name,**metrics(ev,pred))
                rows.append(rec)
                tables[name] = counts(ev,pred)
                values,n,iou = tables[name]
                for ic,cat in enumerate(ev.categories):
                    use = ev.c==ic
                    mask = ev.small[use]
                    bycat.append(dict(track=t,method=name,category=cat,n=int(use.sum()),
                              instance=100*values[use,0].mean(),small_n=int(mask.sum()),
                              small=100*iou[use][mask].mean() if mask.any() else "",
                              missed=((n[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                              absent_fp=((n[use]>0)&(ev.gt[use]==0)).sum(),
                              absent_points=n[use][ev.gt[use]==0].sum()))
                if name=="adaptive":
                    print(stage,rec,flush=True)
            for name,refs in (("adaptive",("fixed","raw","pooled","no_risk","two","old_two","old_multi")),
                              ("two",("dual_two",)),("raw",("fixed",))):
                for ref in refs:
                    a,b = tables[ref],tables[name]
                    pairs.append(dict(track=t,method=name,reference=ref,
                                **compare(ev,preds[ref],preds[name],a,b),
                                absent_removed=((ev.gt==0)&(a[1]>0)&(b[1]==0)).sum(),
                                absent_created=((ev.gt==0)&(a[1]==0)&(b[1]>0)).sum(),
                                zero_fixed=(ev.small&(a[2]==0)&(b[2]>0)).sum(),
                                zero_created=(ev.small&(a[2]>0)&(b[2]==0)).sum()))
            if stage=="test":
                for i,j in zip(*np.nonzero(ev.small|((ev.gt==0)&ev.legal))):
                    oid,cat = ev.objects[i]
                    item = dict(track=t,id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
                    for key in ("fixed","raw","pooled","adaptive","old_two","two"):
                        item[key+"_n"] = tables[key][1][i,j]
                        item[key+"_hit"] = int(((ev.y[i]==j)&(preds[key][i]==j)).sum())
                        item[key+"_iou"] = tables[key][2][i,j]
                    part_rows.append(item)
    for suffix,items in [("",rows),("_paired",pairs),("_categories",bycat),("_calibration",cal),
                         ("_actions",action_rows),("_parts",part_rows),("_seeds",seeds)]:
        if items:
            write(stage+suffix+".csv",items)
    np.savez_compressed(CACHE/(stage+"_predictions.npz"),**archive)
    assert check()==lock["prior"]


if __name__=="__main__":
    run(sys.argv[1])
