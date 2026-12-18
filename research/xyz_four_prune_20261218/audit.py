"""Recount with NumPy and resample identical objects for every contrast."""
from sources import ROOT,OUT,CACHE,read,sha,dump,write,truth,part_scores,context
from ablate import CONFIG,plancheck,LOCK
from extra import EXTRA,PLAN
import csv
import numpy as np


def bootstrap(c):
    weights=np.zeros((3000,len(c)),np.float64)
    rng=np.random.default_rng(31126)
    for k in range(16):
        pos=np.flatnonzero(c==k)
        for i in range(0,len(weights),100):
            choice=rng.integers(len(pos),size=(100,len(pos)))
            ids=np.arange(100)[:,None]*len(pos)+choice
            weights[i:i+100,pos]=np.bincount(ids.ravel(),minlength=100*len(pos)).reshape(100,-1)
    return weights


def verify(stage):
    if stage=="tune":
        ev=context(stage)
        c,k,y=ev.c,ev.k,ev.y
    else:
        c,k,y=truth(stage)
        ev=context(stage)
    tables={}
    for s in ("","_extra"):
        with (ROOT/(stage+s+".csv")).open(encoding="utf-8-sig") as f:
            tables.update({r["method"]:r for r in csv.DictReader(f)})
    assert set(tables)==set(CONFIG)|set(EXTRA)
    if stage!="tune":
        with np.load(CACHE/f"{stage}_pred.npz") as prev,np.load(OUT/f"{stage}_pred.npz") as z:
            assert np.array_equal(prev["fusion"],z["full"])
    rows,cat,scores=[],[],[]
    for name,r in tables.items():
        tag="extra" if name in EXTRA else "pred"
        with np.load(OUT/f"{stage}_{tag}.npz") as z:
            p=z[name]
        assert p.shape==(len(y),2048) and (p<k[:,None]).all()
        iou,gt,n,h=part_scores(y,p)
        small=(gt>0)&(gt<=102)
        obj=1-(1-iou).sum(1)/k
        sub=(iou*small).sum(1)
        absent=(gt==0)&(n>0)
        missed=small&(n==0)
        zero=small&(h==0)
        cat_iou=[obj[c==i].mean() for i in range(16)]
        stats=dict(instance=obj.mean()*100,category=np.mean(cat_iou)*100,small=iou[small].mean()*100,
                accuracy=100*(p==y).mean(),missed=missed.sum(),zero_hit=zero.sum(),absent_fp=absent.sum(),
                absent_points=n[gt==0].sum(),small_extra=(n-h)[small].sum())
        for field,val in stats.items():
            assert abs(float(r[field])-val)<1e-8,(name,field)
        if name=="full":
            ref=stats
            refpred=p
            ma,fp,zh=missed,absent,zero
            before=obj
        for i,label in enumerate(ev.categories):
            use=c==i
            cat.append(dict(method=name,category=label,objects=use.sum(),instance=100*cat_iou[i],
                            delta=100*(obj[use]-before[use]).mean(),small_n=small[use].sum(),
                            small=100*sub[use].sum()/small[use].sum() if small[use].any() else "",
                            missed=missed[use].sum(),zero_hit=zero[use].sum(),absent_fp=absent[use].sum()))
        scores.append(np.stack([obj,sub]))
        rows.append(dict(method=name,**stats,delta=stats["instance"]-ref["instance"],
                 small_delta=stats["small"]-ref["small"],improved=(obj>before+1e-10).sum(),
                 worse=(obj<before-1e-10).sum(),fixed=((p==y)&(refpred!=y)).sum(),
                 harmed=((p!=y)&(refpred==y)).sum(),recovered=(ma&~missed).sum(),
                 recovered_hit=(ma&~zero).sum(),new_misses=(~ma&missed).sum(),
                 zero_fixed=(zh&~zero).sum(),zero_added=(~zh&zero).sum(),
                 fp_removed=(fp&~absent).sum(),fp_added=(~fp&absent).sum()))
    w=bootstrap(c)
    stat=np.stack(scores)
    res=w@(stat-stat[0]).reshape(-1,len(c)).T
    res=res.reshape(len(w),len(stat),2)
    res[:,:,0]*=100/len(c)
    res[:,:,1]*=100/(w@small.sum(1))[:,None]
    lo,hi=np.percentile(res,[2.5,97.5],axis=0)
    for i,r in enumerate(rows):
        r.update(low=lo[i,0],high=hi[i,0],small_low=lo[i,1],small_high=hi[i,1])
    write(stage+"_paired.csv",rows)
    write(stage+"_categories.csv",cat)
    print(stage,len(c),len(rows),flush=True)
    return dict(n=len(c),small=int(small.sum()),variants=len(rows),table=sha(ROOT/(stage+"_paired.csv")),
                pred=sha(OUT/f"{stage}_pred.npz"),extra=sha(OUT/f"{stage}_extra.npz"))


if __name__=="__main__":
    a=plancheck()
    assert read(PLAN)["code"]==sha(ROOT/"extra.py")
    checks={s:verify(s) for s in ("tune","review","test")}
    assert a==plancheck()
    dump(ROOT/"verified.json",dict(checked=checks,locked=sha(LOCK),extra=sha(PLAN),
           sources={s:read(OUT/f"{s}.json") for s in ("tune","review","test")}))
