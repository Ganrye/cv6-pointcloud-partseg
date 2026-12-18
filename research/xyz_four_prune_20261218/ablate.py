"""Inference ablations. Every configuration keeps the same four XYZ experts."""
import sys
import numpy as np
import torch
from sources import (ROOT,OLD,OUT,GEO,RET,BANK,CACHE,ids,sha,read,dump,setup,gpu,data,
                     context,metrics,counts,compare,write,unchanged)
from methods import Experiment
from regions import extract
from fit import features,predict as spatial_predict
from spatial import adjust,correction_terms
from train_geo import array,predict as geo_predict
from study_geo import field,evidence,fuse
from consensus import restrict
from fusion import to_np,locked

LOCK=ROOT/"locked.json"

# First field names the input to spatial adjustment. A single mirror is shared
# where possible. 'shape' removes the 20-reference presence head completely.
CONFIG={
 "full":("dual","both","closed"),
 "no_189":("point","both","closed"),
 "rule_instead_189":("rule","both","closed"),
 "no_adaptive":("no_vote","both","closed"),
 "reuse_five":("five","both","closed"),
 "no_old_mirror":("no_hybrid","both","closed"),
 "no_four_mirror":("no_sym","both","closed"),
 "no_mirrors":("neither","both","closed"),
 "one_mirror":("shared","both","closed"),
 "no_old_branch":("four_sym","both","closed"),
 "no_presence_net":("dual","shape","closed"),
 "no_structure_net":("dual","presence","closed"),
 "no_point_adjust":("dual","no_point","closed"),
 "no_weak_boost":("dual","no_boost","closed"),
 "no_presence_penalty":("dual","no_penalty","closed"),
 "no_adjust":("dual","off","closed"),
 "no_geometry":("dual","both","off"),
 "no_constraint":("dual","both","open"),
 "no_geo_boost":("dual","both","no_boost"),
 "no_post":("dual","off","off"),
 "four_only":("four","off","off"),
 "four_mirror":("four_sym","off","off"),
 "four_geometry":("four_sym","off","closed"),
 "four_adjust":("four_sym","both","off"),
 "four_no_mirror_post":("four","both","closed"),
 "four_shape":("four_sym","shape","closed"),
 "four_shape_no_mirror":("four","shape","closed"),
 "four_presence":("four_sym","presence","closed"),
 "four_presence_no_mirror":("four","presence","closed"),
 "shared_189":("lean","both","closed"),
 "shared_189_shape":("lean","shape","closed"),
 "shared_189_presence":("lean","presence","closed"),
 "shared_vote_shape":("simple","shape","closed"),
 "shared_vote_presence":("simple","presence","closed"),
 "shared_vote":("simple","both","closed"),
 "no_twenty":("no_vote","shape","closed"),
 "no_twenty_five":("five","shape","closed"),
 "no_twenty_plain":("lean_raw","shape","closed"),
 "shared_189_no_geo":("lean","both","off"),
 "shared_189_shape_no_geo":("lean","shape","off"),
 "four_shape_no_geo":("four_sym","shape","off"),
 "four_presence_no_geo":("four_sym","presence","off"),
}
# Multi-removals combining the four experts with at most one mirror and
# without a separate adaptive point-matching branch.
COMPACT=[name for name,(src,adj,end) in CONFIG.items()
         if src in ("lean","lean_raw","simple","four","four_sym") and adj!="off"]
# No additional 20-neighbor statistics or pointwise retrieval required.
FIVE_ONLY=[name for name in COMPACT if CONFIG[name][1]=="shape"]


def geo_finish(p,fields,votes,mode):
    before=p.argmax(-1)
    if mode=="off":
        return before
    q=fuse(p,evidence(p,fields),.65,0. if mode=="no_boost" else 1.5)
    proposal=q.argmax(-1)
    return proposal if mode=="open" else restrict(before,proposal,votes,9)


def local_terms(split,ix,x,src,p,exists):
    rows=[]
    for j in range(0,len(p),24):
        sl=slice(j,j+24)
        rows.append(extract(x[sl],p[sl],src[sl]))
    packed={k:torch.cat([r[k] for r in rows]) for k in rows[0]}
    obj,pt,lab,i,j,aux=features(split,packed,ix)
    s,q=spatial_predict("shape",obj,pt,lab)
    independent=torch.zeros_like(exists)
    independent[i,j]=s
    local,risk,boost=correction_terms(p,exists,pt[...,0],q,s,i,j,aux["index"][i,j],aux["inverse"])
    shape_risk=torch.zeros_like(exists)
    shape_risk[i,j]=(1-independent[i,j]).square()
    return local,risk,boost,shape_risk[:,None]


def spatial(p,mode,terms,exists):
    if mode=="off":
        return p
    if mode=="presence":
        # Keep the original <=256 occupancy mask, skip connectivity and the
        # spatial MLP. Only the legacy presence estimate contributes.
        labels=p.argmax(2)
        n=torch.zeros_like(exists).scatter_add_(1,labels,torch.ones_like(p[...,0]))
        risk=((1-exists).square()*(n<=256))[:,None]
        z=p*torch.exp(-5*risk)
        return z/z.sum(2,True).clamp_min(1e-12)
    local,risk,boost,independent=terms
    return adjust(p,(local,independent if mode=="shape" else risk,boost),
                  0. if mode=="no_point" else .25,
                  0. if mode=="no_penalty" else 5.,0. if mode=="no_boost" else 1.)


class Branches:
    def __init__(self,stage):
        self.split,self.ix=ids(stage)
        rec=read(OUT/f"{stage}.json")
        assert rec["previous"]==unchanged() and rec["four"]==sha(CACHE/f"{stage}_mix.npz")
        assert rec["cache"]==sha(OUT/f"{stage}_first.npz")
        self.x=gpu(data(self.split,"x")[self.ix])
        self.src=gpu(data(self.split,"src")[self.ix]).long()
        ev=Experiment(self.split,self.ix)
        self.ev=ev
        self.exists=ev.exists
        self.vote=ev.distribution((.035,50,60))
        del ev.scores,ev.labels,ev.sim
        self.w=(ev.group*1.2).clamp(max=.65)
        with np.load(CACHE/f"{stage}_mix.npz") as z:
            self.four=gpu(z["four"])
        with np.load(OUT/f"{stage}_first.npz") as z:
            self.point=gpu(z["point"])
            self.rule=gpu(z["rule"])
        self.votes=geo_predict(self.split,self.ix,"geometry")
        idx=gpu(array(self.split,"geometry_idx")[self.ix]).long()
        inv=gpu(array(self.split,"inverse")[self.ix]).long()
        self.fields=field(idx,self.votes,inv)

    def stream(self,code):
        ev=self.ev
        sym=lambda p:ev.reflect(p,"old")
        if code=="four":
            return self.four
        if code=="four_sym":
            return sym(self.four)
        p={"point":self.point,"rule":self.rule}.get(code,ev.p)
        if code not in ("no_vote","lean","lean_raw"):
            vote=ev.v if code in ("five","simple") else self.vote
            p=(1-self.w)*p+self.w*vote
        if code in ("shared","lean","simple"):
            return sym(.5*p+.5*self.four)
        if code not in ("no_hybrid","neither","lean_raw"):
            p=ev.reflect(p,"hybrid")
        q=self.four if code in ("no_sym","neither","lean_raw") else sym(self.four)
        return .5*p+.5*q

    def run(self):
        out={}
        for src in dict.fromkeys(z[0] for z in CONFIG.values()):
            p=self.stream(src)
            assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones_like(p[...,0]),atol=3e-5)
            terms=local_terms(self.split,self.ix,self.x,self.src,p,self.exists)
            for name,(branch,mode,end) in CONFIG.items():
                if src!=branch:
                    continue
                z=spatial(p,mode,terms,self.exists)
                out[name]=to_np(geo_finish(z,self.fields,self.votes,end))
            del terms,p,z
        return out


def plancheck():
    a=read(LOCK)
    assert a["prior"]==unchanged() and a["source"]==sha(ROOT/"ablate.py")
    assert a["tune"]==sha(ROOT/"tune.csv")
    return a


def select(rows):
    table={r["method"]:r for r in rows}
    base=table["full"]
    # Main compact choice: maximize instance with at least two blocks removed.
    # Among near-equals (0.02 pp) prefer fewer missed/false parts.
    def best(pool):
        top=max(table[k]["instance"] for k in pool)
        keep=[k for k in pool if table[k]["instance"]>=top-.02]
        return min(keep,key=lambda k:(sum(table[k][a] for a in ("missed","zero_hit","absent_fp")),
                                      -table[k]["small"],-table[k]["instance"]))
    choice=dict(compact=best(COMPACT),five_only=best(FIVE_ONLY),
                one_branch=best([k for k in COMPACT if CONFIG[k][0] in ("four","four_sym")]),
                no_structure=best([k for k in COMPACT if CONFIG[k][1]=="presence"]))
    print("tune selected",choice,flush=True)
    dump(LOCK,dict(prior=unchanged(),source=sha(ROOT/"ablate.py"),tune=sha(ROOT/"tune.csv"),
         configurations=CONFIG,selected=choice,baseline=base))


@torch.no_grad()
def main(stage):
    setup()
    if stage=="tune":
        if LOCK.exists():
            raise FileExistsError("Selection locked")
    else:
        assert stage in ("review","test")
        plan=plancheck()
    run=Branches(stage)
    out=run.run()
    del run
    ev=context(stage)
    if stage!="tune":
        with np.load(CACHE/f"{stage}_pred.npz") as prev:
            for key,prior in [("full","fusion"),("no_old_branch","replace"),("four_only","four_before_sym"),
                              ("four_mirror","four_sym"),("no_geometry","before_geo"),("no_post","blend_only")]:
                assert np.array_equal(out[key],prev[prior]),key
    rows=[]
    for name in CONFIG:
        p=out[name]
        assert p.shape==ev.y.shape and (p<ev.k[:,None]).all()
        rows.append(dict(method=name,**metrics(ev,p)))
    write(stage+".csv",rows)
    np.savez_compressed(OUT/f"{stage}_pred.npz",**out)
    if stage=="tune":
        assert abs(rows[0]["instance"]-locked()["best"]["instance"])<1e-8
        select(rows)
    else:
        assert plan==plancheck()
    print(stage,"baseline",rows[0],flush=True)
    for r in sorted(rows,key=lambda a:-a["instance"])[:6]:
        print(r["method"],round(r["instance"],4),round(r["small"],4),r["missed"],r["absent_fp"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
