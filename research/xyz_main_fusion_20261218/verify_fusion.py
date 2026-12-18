"""Independent CPU checks and a no-vision input isolation test."""
import csv
import numpy as np
import torch
from xyz_gate import HERE,CACHE,GEO,BANK,W,FIT,SEEDS,ids,sha,dump,read,features,disable_visual,mix
from fusion import locked,LOCK
from verify_gain import truth,part_scores


def isolation():
    torch.manual_seed(18)
    n=2
    def prob():
        return torch.randn(n,2048,6).softmax(-1)
    x=torch.randn(n,2048,3)
    c=torch.tensor([0,1])
    p,b,a=prob(),prob(),prob()
    b[:,409:]=0
    def stripped(q,v):
        inputs,experts,mask=features(x,c,p,b,q,v,a)
        feat,valid=disable_visual(inputs,mask)
        assert not valid[...,2].any()
        return feat,valid,experts
    f0,m0,z0=stripped(prob(),torch.ones(n,2048,1))
    f1,m1,z1=stripped(prob(),torch.zeros(n,2048,1))
    assert torch.equal(f0,f1) and torch.equal(m0,m1)
    models=[]
    for s in SEEDS:
        model=torch.nn.Sequential(torch.nn.Linear(78,48),torch.nn.ReLU(),torch.nn.Linear(48,24),
                                  torch.nn.ReLU(),torch.nn.Linear(24,4))
        model.load_state_dict(torch.load(W/f"no_vision_{s}.pt",map_location="cpu",weights_only=True))
        models.append(model.eval())
    assert torch.equal(mix(f0,z0,m0,models)[0],mix(f1,z1,m1,models)[0])


def verify(stage):
    c,k,y=truth(stage)
    n=len(c)
    with (HERE/f"{stage}.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    with np.load(CACHE/f"{stage}_pred.npz") as z, np.load(BANK/f"{stage}_consensus.npz") as prev:
        assert set(z.files)==set(r["method"] for r in rows)
        assert np.array_equal(z["closed_iou"],prev["closed_iou"])
        for r in rows:
            p=z[r["method"]]
            assert p.shape==(n,2048) and np.all(p<k[:,None])
            iou,gt,count,hit=part_scores(y,p)
            tiny=(gt>0)&(gt<=102)
            obj=1-(1-iou).sum(1)/k
            values=dict(instance=100*obj.mean(),category=100*np.mean([obj[c==i].mean() for i in range(16)]),
                        small=100*iou[tiny].mean(),accuracy=100*(p==y).mean(),
                        missed=(tiny&(count==0)).sum(),zero_hit=(tiny&(hit==0)).sum(),
                        absent_fp=((gt==0)&(count>0)).sum(),absent_points=count[gt==0].sum(),
                        small_extra=(count-hit)[tiny].sum())
            for key,v in values.items():
                assert abs(float(r[key])-v)<1e-8,(r["method"],key)
        def occupied(p):
            return np.bincount((np.arange(n)[:,None]*6+p).ravel(),minlength=6*n).reshape(n,6)>0
        assert (occupied(z["fusion"])<=occupied(z["before_geo"])).all()
        split,ix=ids(stage)
        slots=np.load(BANK/f"{split}_inverse.npy",mmap_mode="r")[ix]
        geometry=np.load(BANK/f"{split}_geometry_idx.npy",mmap_mode="r")[ix]
        mask=np.zeros((n,2048),bool)
        mask[np.arange(n)[:,None],geometry.reshape(n,-1)]=True
        assert np.all((z["fusion"]==z["before_geo"])|np.take_along_axis(mask,slots,1))
        if locked()["best"]["alpha"]==.5 and locked()["best"]["penalty"]==5.:
            assert np.array_equal(z["fixed_half"],z["fusion"])
    with np.load(CACHE/f"{stage}_mix.npz") as mix_data:
        weights=mix_data["weights"]
        assert np.allclose(weights.sum(1),1,atol=1e-5)
    return dict(objects=n,small=int(tiny.sum()),variants=len(rows),mean_weights=weights.mean(0).tolist(),
                predictions=sha(CACHE/f"{stage}_pred.npz"),table=sha(HERE/f"{stage}.csv"))


if __name__=="__main__":
    torch.set_num_threads(4)
    plan=locked()
    isolation()
    assert not set(ids("tune")[1])&set(ids("review")[1])
    with np.load(CACHE/"tune_mix.npz") as oof:
        assert len(oof["fold"])==930 and set(oof["fold"])==set(range(3))
    summary=dict(review=verify("review"),test=verify("test"),selection=sha(LOCK),
                 previous=read(GEO/"verified.json")["original"],weights=read(FIT)["weights"],
                 no_vision_isolated=True)
    assert plan==locked()
    dump(HERE/"verified.json",summary)
    print(summary["review"],summary["test"])
