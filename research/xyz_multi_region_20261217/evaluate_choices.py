"""Select among whole-region actions. The identity has a guaranteed gain of zero."""
import sys
import numpy as np
import torch
from propose_labels import HERE,CACHE,OLD,TRACKS,setup,read,sha,dump,write,audit
from actions import OPTIONS
from fit_choice import FIT,actions,estimate
from assess_gain import context,metrics,counts,compare
from gain_data import gain

PLAN = HERE/"selection.json"


def best_choice(index,value,n,limit,cut):
    scores = np.full((n,33,6),-np.inf,dtype=np.float32)
    scores[:,:,0] = 0.
    i,j,a = index.T
    scores[i,j,a] = value-cut
    return scores[:,:,:limit+1].argmax(-1).astype(np.uint8)


def apply(options,region,chosen):
    action = np.take_along_axis(chosen,region,axis=1)
    return np.take_along_axis(options,action[:,None],axis=1)[:,0]


class Menu:
    def __init__(self,z,t):
        self.region = z["region"]
        self.options = z[t+"_options"]
        self.index = z[t+"_index"]
        self.scores = estimate(z[t+"_x"],z[t+"_bound"])
        self.mean,self.sd = self.scores.mean(0),self.scores.std(0)
        assert np.isfinite(self.mean).all()
        assert np.all((self.index[:,2]>0)&(self.index[:,2]<=len(OPTIONS)))

    def decide(self,limit=5,cut=0.,penalty=0.,seed=None):
        score = self.mean-penalty*self.sd if seed is None else self.scores[seed]
        choice = best_choice(self.index,score,len(self.region),limit,cut)
        result = apply(self.options,self.region,choice)
        assert np.all((self.region<32)|(result==self.options[:,0]))
        return result,choice


def select():
    if PLAN.exists():
        raise FileExistsError("Selection already locked.")
    ev = context("tune")
    with np.load(OLD/"cache/tune.npz") as past:
        assert len(past["region"])==ev.n
    from geometry import BANK
    rows,ref,chosen = [],{},{}
    with actions("tune") as z,np.load(BANK/"tune_consensus.npz") as prev:
        for t in TRACKS:
            m = Menu(z,t)
            base = metrics(ev,prev["half_"+t])
            ref[t] = base
            grid = []
            for cut in (0.,.002,.005,.01,.025,.05):
                for penalty in (0.,.5,1.,2.):
                    pred,choice = m.decide(cut=cut,penalty=penalty)
                    result = metrics(ev,pred)
                    excess = sum(max(0,result[k]-base[k]) for k in ("missed","zero_hit","absent_fp"))
                    grid.append(dict(track=t,cut=cut,penalty=penalty,excess=excess,**result))
            rows.extend(grid)
            chosen[t] = min(grid,key=lambda r:(r["excess"],-r["instance"],-r["small"],r["cut"],r["penalty"]))
            print(t,chosen[t],flush=True)
    write("grid.csv",rows)
    dump(PLAN,dict(prior=audit(),trained=sha(FIT),grid=sha(HERE/"grid.csv"),ref=ref,chosen=chosen))


def diagnostics(ev,m,chosen,pred):
    # Ground truth enters only after the predicted choices are fixed.
    actual = []
    for j in range(0,ev.n,128):
        sl = slice(j,j+128)
        actual.append(gain(*[torch.as_tensor(a[sl]).long() for a in
                            (m.options[:,0],pred,m.region,ev.y,ev.k)]).numpy())
    actual = np.concatenate(actual)*100
    estimates = np.zeros_like(actual)
    i,j,a = m.index.T
    accepted = chosen[i,j]==a
    estimates[i[accepted],j[accepted]] = m.mean[accepted]
    info = []
    for key,name in enumerate(OPTIONS,1):
        sel = chosen[:,:32]==key
        v = actual[sel]
        info.append(dict(option=name,available=int((a==key).sum()),accepted=len(v),
                         positive=int((v>0).sum()),negative=int((v<0).sum()),neutral=int((v==0).sum()),
                         mean_estimated_pp=float(estimates[sel].mean()) if len(v) else "",
                         mean_actual_pp=float(v.mean()) if len(v) else ""))
    return info


def opportunities(ev,m,preds):
    out = []
    for ref in ("whole4","full"):
        _,n,iou = counts(ev,preds[ref])
        missed = ev.small&(n==0)
        wrong = (ev.gt==0)&(n>0)
        possible = np.zeros_like(missed)
        immutable = np.ones_like(ev.y,dtype=bool)
        for option in range(6):
            p = m.options[:,option]
            possible |= counts(ev,p)[2]>0
            immutable &= p==m.options[:,0]
            if option not in (1,2,5):
                continue
            stuck = np.zeros_like(wrong)
            r,s = np.nonzero(immutable)
            stuck[r,m.options[r,0,s]] = True
            out.append(dict(reference=ref,options=option,missed=int(missed.sum()),
                            possible_hit=int((missed&possible).sum()),absent_fp=int(wrong.sum()),
                            immutable_absent=int((wrong&stuck).sum())))
    return out


def evaluate(stage):
    plan = read(PLAN)
    assert audit()==plan["prior"] and sha(FIT)==plan["trained"]
    ev = context(stage)
    scores,pairs,categories,detail,diag,opps,seeds = [],[],[],[],[],[],[]
    predictions = {}
    with actions(stage) as z,np.load(OLD/"cache"/(stage+"_predictions.npz")) as prev:
        for t in TRACKS:
            m = Menu(z,t)
            controls = ("shape","direct","whole4","local4","local2_prior","local4_prior","full","full_scaled_zero")
            preds = {key:prev[t+"_"+key] for key in controls}
            assert np.array_equal(preds["shape"],m.options[:,0]) and np.array_equal(preds["direct"],m.options[:,1])
            cfg = {k:plan["chosen"][t][k] for k in ("cut","penalty")}
            preds["zero"],_ = m.decide()
            for key,limit in (("one",1),("two",2),("multi",5)):
                preds[key],chosen = m.decide(limit=limit,**cfg)
            np.savez_compressed(CACHE/f"{stage}_{t}_choices.npz",choice=chosen,mean=m.mean,sd=m.sd,index=m.index)
            for row in diagnostics(ev,m,chosen,preds["multi"]):
                diag.append(dict(track=t,**row))
            for row in opportunities(ev,m,preds):
                opps.append(dict(track=t,**row))
            for i,seed in enumerate(read(FIT)["seeds"]):
                p,_ = m.decide(cut=cfg["cut"],seed=i)
                seeds.append(dict(track=t,seed=seed,**metrics(ev,p)))
            parts = {}
            for name,p in preds.items():
                predictions[t+"_"+name] = p
                scores.append(dict(track=t,method=name,**metrics(ev,p)))
                parts[name] = counts(ev,p)
                values,n,iou = parts[name]
                for j,category in enumerate(ev.categories):
                    use = ev.c==j
                    mask = ev.small[use]
                    categories.append(dict(track=t,method=name,category=category,n=use.sum(),
                         instance=100*values[use,0].mean(),small_n=mask.sum(),
                         small=100*iou[use][mask].mean() if mask.any() else "",
                         missed=((n[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                         absent_fp=((ev.gt[use]==0)&(n[use]>0)).sum()))
            previous = "local2_prior" if t=="joint" else "local4_prior"
            for ref in ("whole4","full","full_scaled_zero",previous,"one","two"):
                before,after = parts[ref],parts["multi"]
                pairs.append(dict(track=t,reference=ref,**compare(ev,preds[ref],preds["multi"],before,after),
                             absent_removed=((ev.gt==0)&(before[1]>0)&(after[1]==0)).sum(),
                             absent_created=((ev.gt==0)&(before[1]==0)&(after[1]>0)).sum(),
                             zero_fixed=(ev.small&(before[2]==0)&(after[2]>0)).sum(),
                             zero_created=(ev.small&(before[2]>0)&(after[2]==0)).sum()))
            if stage=="test":
                for i,j in zip(*np.nonzero(ev.small|((ev.gt==0)&ev.legal))):
                    oid,cat = ev.objects[i]
                    item = dict(track=t,id=oid,category=cat,part=ev.off[i]+j,gt=ev.gt[i,j])
                    for key in ("whole4","full","full_scaled_zero","one","two","multi"):
                        item[key+"_n"] = parts[key][1][i,j]
                        item[key+"_hit"] = int(((ev.y[i]==j)&(preds[key][i]==j)).sum())
                        item[key+"_iou"] = parts[key][2][i,j]
                    detail.append(item)
            print(stage,t,scores[-1],flush=True)
    for suffix,rows in [("",scores),("_paired",pairs),("_categories",categories),("_parts",detail),
                        ("_choices",diag),("_opportunity",opps),("_seeds",seeds)]:
        if rows:
            write(stage+suffix+".csv",rows)
    np.savez_compressed(CACHE/(stage+"_predictions.npz"),**predictions)
    assert audit()==plan["prior"]


if __name__=="__main__":
    setup()
    stage = sys.argv[1]
    if stage=="tune":
        select()
    elif stage in ("review","test"):
        evaluate(stage)
    else:
        raise ValueError(stage)
