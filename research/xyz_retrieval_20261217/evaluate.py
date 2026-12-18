"""Select on tune, check on review, then compare locked rules on test."""
import csv
import json
import sys
from prepare import HERE, CACHE, BASE, DATA, PREV, check, data, gpu, read
import paired
import numpy as np
import torch

GRID = (0., .10, .20, .30, .40, .50)
KEYS = ("instance","category","small","accuracy")


def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Evaluation:
    def __init__(self, split, indices):
        self.meta = read(DATA/split/"objects.json")
        self.categories = self.meta["categories"]
        self.c = data(split,"c")[indices].astype(int)
        self.off = np.array([p[0] for p in self.meta["parts"]])[self.c]
        self.n = len(self.c)
        self.y = data(split,"y")[indices].astype(int)-self.off[:,None]
        self.k = np.array([len(p) for p in self.meta["parts"]])[self.c]
        self.i = np.arange(self.n)[:,None]
        self.legal = np.arange(6)<self.k[:,None]
        self.gt = self.count(self.y)
        self.small = (self.gt>0)&(self.gt<=102)
        with np.load(CACHE/(split+".npz")) as z:
            self.p,self.v,self.random,self.pair,self.alpha = [
                gpu(z[key][indices]) for key in ("base","vote","random","pair","alpha")]
            self.candidate = np.zeros_like(self.y,dtype=bool)
            self.candidate[self.i,z["candidate"][indices]] = True
        self.row = torch.arange(self.n,device="cuda")[:,None]
        self.pair = self.pair.long()
        self.alpha = self.alpha[...,None]

    def count(self,z):
        return np.bincount((6*self.i+z).ravel(),minlength=self.n*6).reshape(self.n,6)

    def metrics(self,pred):
        assert np.all((0<=pred)&(pred<self.k[:,None]))
        tp = self.count(np.where(self.y==pred,self.y,0))
        tp[:,0] -= (self.y!=pred).sum(1)
        union = self.gt+self.count(pred)-tp
        iou = np.divide(tp,union,out=np.ones_like(tp,dtype=float),where=union>0)
        obj = (iou*self.legal).sum(1)/self.k
        cats = np.bincount(self.c,weights=obj)/np.bincount(self.c)
        return dict(instance=100*obj.mean(),category=100*cats.mean(),
                    small=100*iou[self.small].mean(),accuracy=100*(self.y==pred).mean()), obj

    def predict(self, weight, mirror, random=False):
        if isinstance(weight,list):
            weight = gpu(np.array(weight,dtype=np.float32)[self.c])[:,None,None]
        prob = (1-weight)*self.p + weight*(self.random if random else self.v)
        if mirror:
            prob = prob + self.alpha*(prob[self.row,self.pair]-prob)
        return prob.argmax(-1).cpu().numpy()


def tune(ids):
    ev = Evaluation("val",ids)
    rows = []
    for mirror in (False,True):
        for w in GRID:
            result, _ = ev.metrics(ev.predict(w,mirror))
            rows.append(dict(mirror=mirror,weight=w,**result))
    write("tune.csv",rows)
    best = max(rows,key=lambda r:r["instance"])
    # Compare a class-specific shrinkage rule with the global scalar.
    scores = np.stack([ev.metrics(ev.predict(w,best["mirror"]))[1] for w in GRID])
    grouped = []
    for j in range(16):
        use = ev.c==j
        # Add 30 pseudo-objects with the overall tune curve for small categories.
        score = scores[:,use].sum(1)+30*scores.mean(1)
        grouped.append(GRID[score.argmax()])
    plan = dict(primary=best,grouped=grouped,classes=ev.categories,
                criterion="maximum tune Instance mIoU; grouped comparison shrunk by 30 objects",
                hashes=check())
    (HERE/"lock.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf8")
    print("tune",best,grouped,flush=True)
    return plan


def report(split,ids,plan):
    ev = Evaluation(split,ids)
    w = plan["primary"]["weight"]
    sym = plan["primary"]["mirror"]
    rules = [("baseline",0.,False,False),("mirror",0.,True,False),
             ("random",w,sym,True),("retrieval",w,False,False),
             ("both",w,True,False),("grouped",plan["grouped"],sym,False),
             ("vote_only",1.,False,False),("random_only",1.,False,True)]
    rows, detail, obj_scores = [],[],{}
    base = ev.predict(0.,False)
    best = ev.predict(w,sym)
    for name,weight,mirror,random in rules:
        pred = ev.predict(weight,mirror,random)
        result,obj = ev.metrics(pred)
        obj_scores[name] = obj
        fixed = (pred==ev.y)&(base!=ev.y)
        harmed = (base==ev.y)&(pred!=ev.y)
        delta = obj-obj_scores["baseline"]
        rows.append(dict(model=name,**result,delta_pp=100*delta.mean(),
                         fixed=fixed.sum(),harmed=harmed.sum(),outside_fixed=fixed[~ev.candidate].sum(),
                         outside_harmed=harmed[~ev.candidate].sum()))
        print(split,name,*(round(v,4) for v in result.values()),flush=True)
    for j,category in enumerate(ev.categories):
        use = ev.c==j
        detail.append(dict(category=category,n=use.sum(),weight=plan["grouped"][j],
                           **{k:100*v[use].mean() for k,v in obj_scores.items()},
                           primary_delta=100*(obj_scores["both" if sym else "retrieval"][use]-
                                              obj_scores["baseline"][use]).mean()))
    label = "review" if split=="val" else "test"
    write(label+".csv",rows)
    write(label+"_categories.csv",detail)
    if split=="test":
        paired.DEST = HERE/"paired"
        paired.DEST.mkdir(exist_ok=True)
        stats = paired.summarize(ev.meta,ev.c,ev.y+ev.off[:,None],base+ev.off[:,None],best+ev.off[:,None])
        best_metrics,_ = ev.metrics(best)
        for k in KEYS:
            assert abs(stats[k+"_old"]-read(PREV/"paired/summary.json")["metrics"][k+"_new"])<1e-9
            assert abs(stats[k+"_new"]-best_metrics[k])<1e-9
        (paired.DEST/"summary.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
        grouped = ev.predict(plan["grouped"],sym)
        paired.DEST = HERE/"grouped_paired"
        paired.DEST.mkdir(exist_ok=True)
        group_stats = paired.summarize(ev.meta,ev.c,ev.y+ev.off[:,None],base+ev.off[:,None],grouped+ev.off[:,None])
        group_metrics,_ = ev.metrics(grouped)
        for k in KEYS:
            assert abs(group_stats[k+"_new"]-group_metrics[k])<1e-9
        (paired.DEST/"summary.json").write_text(json.dumps(group_stats,indent=2)+"\n",encoding="utf8")
        def contributions(folder):
            with (HERE/folder/"objects.csv").open(encoding="utf-8-sig",newline="") as f:
                return np.array([[float(r["new_iou"]),float(r["small_new_sum"]),int(r["small_n"]),
                                  int(r["correct_new"]),2048] for r in csv.DictReader(f)])
        a,b = contributions("grouped_paired"),contributions("paired")
        a[:,[0,1,3]] -= b[:,[0,1,3]]
        contrast = dict(delta_pp={k: group_metrics[k]-best_metrics[k] for k in KEYS},
                        ci95_pp=paired.bootstrap(a,ev.c))
        (HERE/"grouped_vs_uniform.json").write_text(json.dumps(contrast,indent=2)+"\n",encoding="utf8")
        print(contrast)
    return rows


def main():
    protocol = read(BASE/"protocol.json")
    assert sorted(protocol["tune"]+protocol["review"])==list(range(1867))
    ids = [r[0] for r in read(DATA/"val/objects.json")["objects"]]
    for section in ("tune","review"):
        assert [ids[i] for i in protocol[section]]==protocol[section+"_ids"]
    if sys.argv[1:]==["test"]:
        plan = read(HERE/"lock.json")
        assert plan["hashes"]==check()==read(CACHE/"done.json")
        report("test",np.arange(2874),plan)
    elif not sys.argv[1:]:
        plan = tune(protocol["tune"])
        report("val",protocol["review"],plan)
    else:
        raise SystemExit("use evaluate.py [test]")


if __name__=="__main__":
    main()
