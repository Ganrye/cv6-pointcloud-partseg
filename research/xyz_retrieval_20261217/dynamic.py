"""Two-expert pointwise blend. Training uses only the 930 tune objects."""
import sys
from prepare import CACHE, HERE, BASE, read, setup, check, gpu, data
from evaluate import Evaluation, write
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import paired

SEEDS = (42,7,123)
WEIGHTS = [CACHE/f"blend_{s}.pt" for s in SEEDS]


def inputs(ev, split, ids):
    xyz = data(split,"x")[ids]
    for j in range(0,ev.n,16):
        sl = slice(j,j+16)
        x = gpu(xyz[sl])
        p,v = ev.p[sl],ev.v[sl]
        kn = torch.cdist(x,x).topk(16,largest=False).indices
        row = torch.arange(len(x),device="cuda")[:,None,None]
        rel = x[row,kn]-x[:,:,None]
        geom = torch.cat((x,rel.mean(2)*10,rel.abs().mean(2)*10,rel.norm(dim=-1).amax(-1,True)*10),2)
        cat = F.one_hot(gpu(ev.c[sl]).long(),16).float()[:,None].expand(-1,2048,-1)
        cols = [geom,cat,(p-v).abs().sum(-1,True),gpu(ev.candidate[sl])[...,None].float()]
        for a,b in ((p,v),(v,p)):
            top,ix = a.topk(2,-1)
            label = ix[:,:,:1]
            mass = a.mean(1,True).expand_as(a)
            cols += [a,top,top[:,:,:1]-top[:,:,1:],b.gather(-1,label),
                     -(a*a.clamp_min(1e-8).log()).sum(-1,True),
                     a[row,kn].mean(2),mass.gather(-1,label),mass.gather(-1,b.argmax(-1,True))]
        yield sl,torch.cat(cols,-1)


def net():
    return nn.Sequential(nn.Linear(66,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1),nn.Sigmoid()).cuda()


def fit(ids):
    if any(p.exists() for p in WEIGHTS):
        raise FileExistsError("Weights exist. Run dynamic.py review or dynamic.py test.")
    ev = Evaluation("val",ids)
    features = torch.cat([x for _,x in inputs(ev,"val",ids)])
    y = gpu(ev.y).long()[...,None]
    a,b = ev.p.gather(2,y),ev.v.gather(2,y)
    for seed,path in zip(SEEDS,WEIGHTS):
        torch.manual_seed(seed)
        g = net()
        opt = torch.optim.AdamW(g.parameters(),lr=.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0002)
        for _ in range(16):
            for ix in torch.randperm(ev.n,device="cuda").split(32):
                w = g(features[ix])
                loss = -((1-w)*a[ix]+w*b[ix]).clamp_min(1e-8).log().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        assert loss.isfinite()
        with path.open("xb") as stream:
            torch.save(g.state_dict(),stream)
        print("trained",seed,flush=True)


@torch.no_grad()
def assess(split,ids):
    gates = []
    for path in WEIGHTS:
        g = net()
        g.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        gates.append(g.eval())
    ev = Evaluation(split,ids)
    weights = torch.cat([torch.stack([g(x) for g in gates]).mean(0) for _,x in inputs(ev,split,ids)])
    p = (1-weights)*ev.p+weights*ev.v
    assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones_like(p[...,0]),atol=1e-5)
    w = weights.squeeze(-1).cpu().numpy()
    base = ev.predict(0.,False)
    rows = []
    for name,prob in (("dynamic",p),("dynamic_mirror",p+ev.alpha*(p[ev.row,ev.pair]-p))):
        pred = prob.argmax(-1).cpu().numpy()
        metrics,obj = ev.metrics(pred)
        fixed = (pred==ev.y)&(base!=ev.y)
        harmed = (base==ev.y)&(pred!=ev.y)
        rows.append(dict(model=name,**metrics,delta_pp=100*(obj-ev.metrics(base)[1]).mean(),
                         fixed=fixed.sum(),harmed=harmed.sum(),outside_fixed=fixed[~ev.candidate].sum(),
                         outside_harmed=harmed[~ev.candidate].sum(),mean_weight=w.mean(),
                         candidate_weight=w[ev.candidate].mean(),other_weight=w[~ev.candidate].mean()))
        print(rows[-1],flush=True)
    write("dynamic_"+("test" if split=="test" else "review")+".csv",rows)
    if split=="test":
        import json
        paired.DEST = HERE/"dynamic_paired"
        paired.DEST.mkdir(exist_ok=True)
        stats = paired.summarize(ev.meta,ev.c,ev.y+ev.off[:,None],base+ev.off[:,None],pred+ev.off[:,None])
        (paired.DEST/"summary.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
        assert abs(stats["instance_new"]-metrics["instance"])<1e-9


if __name__=="__main__":
    setup()
    plan = read(HERE/"lock.json")
    assert check()==plan["hashes"]
    protocol = read(BASE/"protocol.json")
    if sys.argv[1:]==["fit"]:
        fit(protocol["tune"])
        assess("val",protocol["review"])
    elif sys.argv[1:]==["review"]:
        assess("val",protocol["review"])
    elif sys.argv[1:]==["test"]:
        assert check()==read(CACHE/"done.json")
        assess("test",np.arange(2874))
    else:
        raise SystemExit("use dynamic.py fit|review|test")
