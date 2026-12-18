"""Bind the main-style XYZ gate to the existing XYZ spatial and geometric stages."""
import sys
import numpy as np
import torch
from xyz_gate import (HERE,GEO,BANK,RET,CACHE,MODES,check,sha,read,dump,setup,write,
                      ids,data,gpu,predict)
from study_geo import create,field,evidence,fuse
from spatial import adjust,correction_terms
from regions import extract
from fit import features,predict as spatial_predict
from consensus import restrict
sys.path.insert(0,str(HERE.parent/"xyz_region_gain_20261217"))
from assess_gain import context,metrics,compare,counts

LOCK=HERE/"selection.json"
ALPHAS=(.25,.50,.75,1.)
PENALTIES=(2.5,5.,7.5)


def to_np(x):
    return x.cpu().numpy().astype(np.uint8)


class Run:
    def __init__(self,stage):
        self.split,self.ix=ids(stage)
        self.ev=context(stage)
        self.x=data(self.split,"x")[self.ix]
        self.src=data(self.split,"src")[self.ix]
        old,prob,patches,votes=create(stage,("geometry",))
        assert np.array_equal(self.ev.y,old.ev.y) and np.array_equal(self.ev.c,old.ev.c)
        self.orig=old.p
        self.exists=old.ev.exists
        self.votes=votes["geometry"]
        self.fields=field(patches["geometry"],self.votes,old.inverse)
        self.config=read(GEO/"locked.json")["choices"]["iou"]["primary"]
        self.spatial=read(GEO.parent/"xyz_structure_20261217/selection.json")["settings"]["iou"]
        self.base=self.close(prob["iou"])
        with np.load(BANK/f"{stage}_consensus.npz") as prior:
            assert np.array_equal(self.base,prior["closed_iou"])
        self.streams={}
        with np.load(RET/f"{self.split}.npz") as r,np.load(CACHE/f"{stage}_mix.npz") as z:
            pair=gpu(r["pair"][self.ix]).long()
            row=torch.arange(len(pair),device="cuda")[:,None]
            w=gpu(r["alpha"][self.ix])[...,None]
            for key in MODES:
                p=gpu(z[key])
                self.streams[key]=p+w*(p[row,pair]-p)
                if key=="four":
                    self.unsmoothed=to_np(p.argmax(-1))

    def close(self,p):
        e=evidence(p,self.fields)
        mixed=fuse(p,e,self.config["weight"],self.config["boost"])
        return to_np(restrict(p.argmax(-1),mixed.argmax(-1),self.votes,9))

    def prepare(self,key,alpha):
        p=(1-alpha)*self.orig+alpha*self.streams[key]
        assert torch.allclose(p.sum(-1),torch.ones_like(p[...,0]),atol=3.e-5)
        rows=[]
        for j in range(0,len(p),24):
            sl=slice(j,j+24)
            rows.append(extract(gpu(self.x[sl]),p[sl],gpu(self.src[sl]).long()))
        packed={k:torch.cat([r[k] for r in rows]) for k in rows[0]}
        obj,pt,lab,i,j,aux=features(self.split,packed,self.ix)
        s,q=spatial_predict("shape",obj,pt,lab)
        terms=correction_terms(p,self.exists,pt[...,0],q,s,i,j,aux["index"][i,j],aux["inverse"])
        return p,terms

    def merge(self,prepared,penalty):
        p,terms=prepared
        return adjust(p,terms,**dict(self.spatial,penalty=penalty))


@torch.no_grad()
def tune():
    if LOCK.exists():
        raise FileExistsError("Selection is locked")
    initial=check()
    run=Run("tune")
    ref=metrics(run.ev,run.base)
    print("closed_iou",ref,flush=True)
    grid=[]
    for alpha in ALPHAS:
        prep=run.prepare("four",alpha)
        for penalty in PENALTIES:
            pred=run.close(run.merge(prep,penalty))
            r=metrics(run.ev,pred)
            grid.append(dict(alpha=alpha,penalty=penalty,**r))
        print(alpha,[round(r["instance"],4) for r in grid[-3:]],flush=True)
    def rank(r):
        return r["instance"],r["small"],-r["absent_fp"]
    best=max(grid,key=rank)
    # Secondary, pre-defined balance objective. No review or test labels in selection.
    balance=max(grid,key=lambda r:(r["instance"]+.2*r["small"],-r["zero_hit"]))
    write("grid.csv",grid)
    print("selected",best,"balance",balance,flush=True)
    assert initial==check()
    dump(LOCK,dict(training=initial,source=sha(HERE/"fusion.py"),ref=ref,grid=sha(HERE/"grid.csv"),
                   best=best,balance=balance))


def locked():
    config=read(LOCK)
    assert config["training"]==check() and config["source"]==sha(HERE/"fusion.py")
    assert config["grid"]==sha(HERE/"grid.csv")
    return config


@torch.no_grad()
def evaluate(stage):
    plan=locked()
    predict(stage)
    torch.cuda.empty_cache()
    run=Run(stage)
    ev=run.ev
    out=dict(closed_iou=run.base,four_before_sym=run.unsmoothed)
    for key in MODES:
        out[key+"_sym"]=to_np(run.streams[key].argmax(-1))
    a,b=plan["best"],plan["balance"]
    for key,tag,cfg in [("four","fusion",a),("no_vision","fusion_no_vision",a),
                        ("four","balance",b),("four","fixed_half",dict(alpha=.5,penalty=5.)),
                        ("four","replace",dict(alpha=1.,penalty=5.))]:
        raw=run.prepare(key,cfg["alpha"])
        p=run.merge(raw,cfg["penalty"])
        out[tag]=run.close(p)
        if tag=="fusion":
            out["blend_only"]=to_np(raw[0].argmax(-1))
            out["before_geo"]=to_np(p.argmax(-1))
            out["same_penalty"]=run.close(run.merge(raw,5.))
    scores,tables,cat,paired,items=[],{},{},[],[]
    for key,p in out.items():
        assert p.shape==(ev.n,2048) and (p<ev.k[:,None]).all()
        r=dict(method=key,**metrics(ev,p))
        scores.append(r)
        print(stage,key,*(round(r[v],4) for v in ("instance","category","small","accuracy","missed","zero_hit","absent_fp")),flush=True)
        values,n,iou=tables[key]=counts(ev,p)
        for i,name in enumerate(ev.categories):
            use=ev.c==i
            mask=ev.small[use]
            cat[key,i]=dict(method=key,category=name,n=int(use.sum()),
                         instance=100*values[use,0].mean(),small_n=int(mask.sum()),
                         small=100*iou[use][mask].mean() if mask.any() else "",
                         missed=((n[use]==0)&mask).sum(),zero_hit=((iou[use]==0)&mask).sum(),
                         absent_fp=((n[use]>0)&(ev.gt[use]==0)).sum())
    for tag,refs in [("fusion",("closed_iou","fusion_no_vision","four_sym","before_geo","same_penalty")),
                     ("balance",("closed_iou",)),("four_sym",("no_vision_sym","closed_iou"))]:
        for ref in refs:
            x,y=tables[ref],tables[tag]
            paired.append(dict(method=tag,reference=ref,**compare(ev,out[ref],out[tag],x,y),
                          fp_removed=((ev.gt==0)&(x[1]>0)&(y[1]==0)).sum(),
                          fp_added=((ev.gt==0)&(x[1]==0)&(y[1]>0)).sum(),
                          zero_fixed=(ev.small&(x[2]==0)&(y[2]>0)).sum(),
                          zero_added=(ev.small&(x[2]>0)&(y[2]==0)).sum()))
    for i,(oid,name) in enumerate(ev.objects):
        items.append(dict(id=oid,category=name,**{key:100*table[0][i,0] for key,table in tables.items()},
                    delta=100*(tables["fusion"][0][i,0]-tables["closed_iou"][0][i,0])))
    write(stage+".csv",scores)
    write(stage+"_categories.csv",list(cat.values()))
    write(stage+"_paired.csv",paired)
    write(stage+"_objects.csv",items)
    np.savez_compressed(CACHE/f"{stage}_pred.npz",**out)
    assert locked()==plan


if __name__=="__main__":
    setup()
    stage=sys.argv[1]
    assert stage in ("tune","review","test")
    if stage=="tune":
        tune()
    else:
        evaluate(stage)
