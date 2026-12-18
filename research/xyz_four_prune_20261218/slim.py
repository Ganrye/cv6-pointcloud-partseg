"""Replay the reduced XYZ pipeline with the frozen experts' probability caches.

No calls to the separate presence network. 'shared_vote_shape' and 'four_shape'
never access the adaptive-retrieval arrays or the hybrid-mirror patches.
"""
import argparse
import numpy as np
import torch
from sources import (OUT,CACHE,RET,ids,read,sha,setup,gpu,data,metrics,context)
from ablate import (array,geo_predict,field,geo_finish,local_terms,adjust,to_np)
from methods import retrieve
from build import CACHE as POOL

CHOICES=("no_presence_net","shared_shape","no_twenty_five","shared_vote_shape","four_shape")


def blend(stage,case):
    adaptive=case in ("shared_shape","no_presence_net")
    split,ix=ids(stage)
    meta=read(OUT/f"{stage}.json")
    assert sha(CACHE/f"{stage}_mix.npz")==meta["four"]
    assert sha(RET/f"{split}.npz")==meta["retrieval"]
    with np.load(CACHE/f"{stage}_mix.npz") as z:
        p=gpu(z["four"])
    with np.load(RET/f"{split}.npz") as r:
        pair=gpu(r["pair"][ix]).long()
        a=gpu(r["alpha"][ix])[...,None]
        if case!="four_shape":
            left=gpu(r["base"][ix])
            if not adaptive:
                votes=gpu(r["vote"][ix])
    row=torch.arange(len(ix),device=p.device)[:,None]
    def sym(q):
        return q+a*(q[row,pair]-q)
    if case=="four_shape":
        return sym(p)
    if adaptive:
        with np.load(POOL/f"{split}.npz") as z:
            scores,labels,sim=[z[k][ix] for k in ("scores","labels","sim")]
        votes=torch.cat([retrieve(gpu(scores[j:j+128]),gpu(labels[j:j+128]),gpu(sim[j:j+128]),
                                  (.035,50,60)) for j in range(0,len(ix),128)])
    w=gpu(np.array(read(RET.parent/"lock.json")["grouped"],dtype="f")[data(split,"c")[ix]])
    w=(1.2*w[:,None,None]).clamp(max=.65)
    left=(1-w)*left+w*votes
    if case not in ("no_twenty_five","no_presence_net"):
        return sym(.5*left+.5*p)
    with np.load(POOL/f"{split}_mirror.npz") as z:
        others,coef=z["idx"][ix],z["w"][ix]
    result=[]
    for start in range(0,len(ix),128):
        sl=slice(start,start+128)
        w=gpu(coef[sl]).float()
        mass=w.sum(2,True)
        patch=left[row[sl,:,None],gpu(others[sl]).long()]
        avg=(patch*w[...,None]).sum(2)/mass.clamp_min(1e-8)
        avg=(torch.where(mass>0,avg,left[sl])+left[row[sl],pair[sl]])*.5
        result.append(left[sl]+a[sl]*(avg-left[sl]))
    return .5*torch.cat(result)+.5*sym(p)


@torch.no_grad()
def run(stage,case):
    assert case in CHOICES and stage in ("review","test")
    split,ix=ids(stage)
    p=blend(stage,case)
    x,src=gpu(data(split,"x")[ix]),gpu(data(split,"src")[ix]).long()
    # The placeholder never enters the shape-only risk used by adjust().
    local,_,boost,risk=local_terms(split,ix,x,src,p,p.new_zeros(len(ix),6))
    z=adjust(p,(local,risk,boost),.25,5.,1.)
    votes=geo_predict(split,ix,"geometry")
    fields=field(gpu(array(split,"geometry_idx")[ix]).long(),votes,gpu(array(split,"inverse")[ix]).long())
    return to_np(geo_finish(z,fields,votes,"closed"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("review","test"))
    parser.add_argument("--case",choices=(*CHOICES,"all"),default="shared_shape")
    args=parser.parse_args()
    setup()
    for case in CHOICES if args.case=="all" else (args.case,):
        p=run(args.stage,case)
        suffix="extra" if case=="shared_shape" else "pred"
        with np.load(OUT/f"{args.stage}_{suffix}.npz") as z:
            assert np.array_equal(z[case],p)
        print(args.stage,case,metrics(context(args.stage),p),flush=True)
