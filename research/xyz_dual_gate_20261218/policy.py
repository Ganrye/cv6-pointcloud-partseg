"""Fit thresholds only on the 930 tuning objects. Keep prior ensemble penalties."""
import numpy as np
from dual import ROOT,PRIOR,CACHE,TRACKS,read,sha,dump,FIT,actions,setup,state,predict,write
from evaluate_choices import Menu,best_choice,apply,context,metrics

LOCK = ROOT/"selection.json"


class Gate:
    def __init__(self,z,t):
        self.old = Menu(z,t)
        self.region = self.old.region
        self.options = self.old.options
        self.index = self.old.index
        self.cfg = read(PRIOR/"selection.json")["chosen"][t]
        self.reg,self.prob = predict(z[t+"_x"],z[t+"_bound"])
        assert np.isfinite(self.reg).all() and np.isfinite(self.prob).all()
        self.p = self.prob.mean(0)
        self.base = self.reg.mean(0)-self.cfg["penalty"]*self.reg.std(0)

    def choose(self,score,cut,limit=5):
        choice = best_choice(self.index,score,len(self.region),limit,cut)
        return apply(self.options,self.region,choice),choice

    def old_pred(self,limit=5):
        return self.old.decide(limit=limit,cut=self.cfg["cut"],penalty=self.cfg["penalty"])

    def decide(self,common,ranked,limit=5,seed=None,old_reg=False):
        if old_reg:
            value = self.old.mean-self.cfg["penalty"]*self.old.sd
        else:
            value = self.base if seed is None else self.reg[seed]
        prob = self.p if seed is None else self.prob[seed]
        threshold = np.where(self.index[:,2]>=3,ranked,common)
        score = np.where(prob>=threshold,value,-np.inf)
        return self.choose(score,self.cfg["cut"],limit)


def tune():
    setup()
    if LOCK.exists():
        raise FileExistsError("Use a new run directory to retune")
    prior = state()
    assert prior==read(FIT)["prior"]
    ev = context("tune")
    rows,refs,selected = [],{},{}
    with actions("tune") as z:
        for t in TRACKS:
            gate = Gate(z,t)
            ref = metrics(ev,gate.old_pred()[0])
            refs[t] = ref
            grid = []
            for common in (0.,.35,.50,.60):
                for ranked in (.35,.50,.65,.80,.90):
                    if ranked<common:
                        continue
                    pred,choice = gate.decide(common,ranked)
                    stats = metrics(ev,pred)
                    excess = sum(max(0,stats[k]-ref[k]) for k in ("missed","zero_hit","absent_fp"))
                    grid.append(dict(track=t,common=common,ranked=ranked,excess=excess,
                                      accepted=int((choice>0).sum()),**stats))
            rows.extend(grid)
            best = min(grid,key=lambda r:(r["excess"],-r["instance"],-r["small"],r["ranked"],r["common"]))
            selected[t] = dict(common=best["common"],ranked=best["ranked"])
            print(t,ref,best,flush=True)
    write("grid.csv",rows)
    dump(LOCK,dict(previous=prior,training=sha(FIT),grid=sha(ROOT/"grid.csv"),ref=refs,selected=selected))


if __name__=="__main__":
    tune()
