"""Choose a utility on tune only. Model selection does not read review or test."""
from itertools import product
import numpy as np
from targets import ROOT,PREV,CACHE,TRACKS,actions,read,dump,sha,write
from train import validate,scales,infer,MODES
from score import Policy,context,metrics,best_choice,apply,joint_score

LOCK = ROOT/"selection.json"


def utility(out,k,risk,small,recovery,fp,beta):
    gain,tiny,restore,add,p = out.mean(0).T
    # Keep negative gains costly even for candidates with low point correctness.
    base = (.25+.75*p)*gain-beta*out[:,:,0].std(0)-.025*(1-p)*risk
    return base+small*tiny+(100./k)*(recovery*restore-fp*add)


class Study:
    def __init__(self,z,t,k):
        self.index = z[t+"_index"]
        self.options = z[t+"_options"]
        self.region = z["region"]
        self.k = k[self.index[:,0]]
        self.x = z[t+"_x"]
        b = z[t+"_bound"]
        self.scale = scales(b,self.k)
        self.risk = 100*b*(.05+.25*(1-self.x[:,-2])+.70*self.x[:,4])
        old = Policy(z,t)
        assert np.array_equal(old.index,self.index)
        self.old_cfg = read(PREV/"selection.json")["selected"][t]
        self.raw = joint_score(old.p,old.base,old.sd,self.risk,**self.old_cfg)
        self.fixed = old.g.decide(**old.fixed)[0]

    def choose(self,value):
        assert np.isfinite(value).all()
        choice = best_choice(self.index,value,len(self.region),5,0.)
        return apply(self.options,self.region,choice),choice

    def score(self,output,cfg):
        return utility(output,self.k,self.risk,**cfg)

    def predict(self,mode):
        return infer(self.x,self.scale,mode)


def rank(row):
    return (row["excess"],-row["utility"],row["absent_points"])


def tune():
    if LOCK.exists():
        raise FileExistsError("Locked. Use a fresh experiment directory.")
    original = validate()
    ev = context("tune")
    refs = read(PREV/"selection.json")["refs"]
    selected,rows = {},[]
    with actions("tune") as z:
        for t in TRACKS:
            s = Study(z,t,ev.k)
            ref = metrics(ev,s.fixed)
            assert ref==refs[t]
            selected[t] = {}
            for mode in MODES:
                out = s.predict(mode)
                grid = []
                for a,b,c,d in product((.025,.10,.30),(.05,.30,1.),(.10,.50),(.25,.75)):
                    cfg = dict(small=a,recovery=b,fp=c,beta=d)
                    pred,choice = s.choose(s.score(out,cfg))
                    r = metrics(ev,pred)
                    excess = sum(max(0,r[key]-ref[key]) for key in ("missed","zero_hit","absent_fp"))
                    value = r["instance"]+(.20 if t=="joint" else .03)*r["small"]
                    grid.append(dict(track=t,mode=mode,w_small=a,recovery=b,fp=c,beta=d,
                                     excess=excess,utility=value,accepted=int((choice>0).sum()),**r))
                best = min(grid,key=rank)
                selected[t][mode] = dict(small=best["w_small"],recovery=best["recovery"],
                                         fp=best["fp"],beta=best["beta"])
                rows.extend(grid)
                print(best,flush=True)
    write("grid.csv",rows)
    assert original==validate()
    dump(LOCK,dict(training=original,source=sha(ROOT/"select_tasks.py"),selected=selected,
                   ref=refs,grid=sha(ROOT/"grid.csv")))


def locked():
    plan = read(LOCK)
    assert plan["training"]==validate() and plan["source"]==sha(ROOT/"select_tasks.py")
    assert plan["grid"]==sha(ROOT/"grid.csv")
    return plan["selected"]


if __name__=="__main__":
    tune()
