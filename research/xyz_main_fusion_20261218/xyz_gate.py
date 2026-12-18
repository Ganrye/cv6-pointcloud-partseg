"""XYZ-only adaptation of chair_dino/{gate16,retrieval_gate}. No normal feature caches."""
from pathlib import Path
import os, sys, json, csv
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
GEO=HERE.parent/"xyz_geo_proposals_20261217"
RET=HERE.parent/"xyz_retrieval_20261217"/"cache"
CACHE=HERE/"cache"
W=HERE/"weights"
sys.path.insert(0,str(GEO))
from geometry import original,read,dump,sha,DATA,BASE,data,gpu,BANK,setup
from verify import load_networks

SEEDS=(42,7,123)
MODES=("no_vision","four")
FIT=HERE/"gate.json"


def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def state():
    v=read(HERE/"visual.json")
    assert v["source"]==sha(CACHE/"dinov2_vits14_pretrain.pth")
    assert all(v["weights"][str(i)]==sha(W/f"visual_{i}.pt") for i in range(16))
    assert all(sha(DATA/s/"x.npy")==value for s,value in v["xyz"].items())
    prev=read(GEO/"verified.json")
    assert original()==prev["original"] and sha(GEO/"locked.json")==prev["lock_sha256"]
    return dict(upstream=sha(GEO/"verified.json"),visual=sha(HERE/"visual.json"),
                visual_val=sha(CACHE/"val_visual.npz"),source=sha(HERE/"xyz_gate.py"))


def ids(stage):
    if stage=="test":
        return "test",np.arange(2874)
    assert stage in ("tune","review")
    return "val",np.asarray(read(BASE/"protocol.json")[stage])


def network():
    return nn.Sequential(nn.Linear(78,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,4)).cuda()


def features(xyz,cat,p,b,q,v,a):
    kn=torch.cdist(xyz,xyz).topk(16,largest=False).indices
    row=torch.arange(len(p),device=p.device)[:,None,None]
    rel=xyz[row,kn]-xyz[:,:,None]
    geom=torch.cat([rel.abs().mean(2),rel.mean(2),rel.norm(dim=-1).amax(-1,True)],-1)
    def summary(r):
        top=r.topk(2,-1).values
        return [r,top,top[:,:,:1]-top[:,:,1:],-(r*r.clamp_min(1e-8).log()).sum(-1,True)]
    def feat(r,other):
        major=r.argmax(-1,keepdim=True)
        z=summary(r)
        return torch.cat(z[:3]+[other.gather(-1,major),z[3],r[row,kn].mean(2).gather(-1,major)],-1)
    x=torch.cat([feat(p,q),feat(q,p),v/6,xyz,geom*10,(p-q).abs().sum(-1,True),
                 F.one_hot(cat,16).float()[:,None,:].expand(-1,2048,-1)],-1)
    active=b.sum(-1,True)>.5
    diff=lambda left,right:(left-right).abs().sum(-1,True)
    x=torch.cat([x,*summary(b),active*diff(b,p),active*diff(b,q),active],-1)
    m=torch.cat([torch.ones_like(active),active,v>0],-1)
    P=torch.stack([p,b,q],-2)
    x=torch.cat([x,*summary(a),(a.unsqueeze(-2)-P).abs().sum(-1)*m],-1)
    valid=torch.cat([m,torch.ones_like(active)],-1)
    assert x.shape[-1]==78 and x.isfinite().all()
    return x,torch.cat([P,a[:,:,None,:]],-2),valid


def disable_visual(x,m):
    # Zero all visual channels, including cross-expert differences.
    x=x.clone()
    x[:,:,[9,*range(12,25),35,63,77]]=0
    m=m.clone()
    m[:,:,2]=False
    return x,m


@torch.no_grad()
def batches(stage):
    split,idx=ids(stage)
    x,c=data(split,"x"),data(split,"c").reshape(-1)
    legal=read(DATA/split/"objects.json")["parts"]
    lookup=gpu(np.array([l+[-1]*(6-len(l)) for l in legal])).long()
    with np.load(RET/f"{split}.npz") as z,np.load(CACHE/f"{split}_visual.npz") as vis:
        v,d=vis["c"],vis["d"]
        vote,cand,near=z["vote"],z["candidate"],z["near_ids"]
    assert np.all(data("train","c").reshape(-1)[near]==c[:,None])
    assert np.all(np.diff(np.sort(near,axis=1),axis=1)>0)
    model,_=load_networks(False)
    assert model.frozen.net.conv1.in_channels==3
    for j in range(0,len(idx),32):
        ix=idx[j:j+32]
        xyz=gpu(x[ix])
        cat=gpu(c[ix]).long()
        p_all,b_all=[],[]
        for u in range(0,len(ix),8):
            sl=slice(u,u+8)
            p,_,ind,_,patch,*_=model.frozen(xyz[sl].transpose(1,2),F.one_hot(cat[sl],16).float())
            assert np.array_equal(ind.cpu().numpy(),cand[ix[sl]])
            labels=lookup[cat[sl]]
            def local(t):
                vals=t.gather(-1,labels[:,None].clamp_min(0).expand(-1,t.shape[1],-1))
                return vals.masked_fill(labels[:,None]<0,0.)
            p_all.append(local(p))
            b_all.append(torch.zeros_like(p_all[-1]).scatter_(1,ind[...,None].expand(-1,-1,6),local(patch)))
        q=gpu(d[ix])
        views=gpu(v[ix]).float()[...,None]
        a=gpu(vote[ix])
        yield j,features(xyz,cat,torch.cat(p_all),torch.cat(b_all),q,views,a)


def fit(x,prob,valid,train,mode,save=False):
    models=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=network()
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0002)
        for ep in range(16):
            for b in train[torch.randperm(len(train),device="cuda")].split(32):
                w=net(x[b]).masked_fill(~valid[b],-1e5).softmax(-1)
                loss=-(w*prob[b]).sum(-1).clamp_min(1e-8).log().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        assert loss.isfinite()
        if save:
            with (W/f"{mode}_{seed}.pt").open("xb") as f:
                torch.save(net.state_dict(),f)
        models.append(net.eval())
    return models


@torch.no_grad()
def mix(x,P,m,models):
    w=torch.stack([net(x).masked_fill(~m,-1e5).softmax(-1) for net in models]).mean(0)
    assert not w[~m].any()
    prob=(w[...,None]*P).sum(-2)
    assert torch.allclose(prob.sum(-1),torch.ones_like(w[...,0]),atol=1e-5)
    return prob,w


def train():
    if FIT.exists() or any(W.glob("four_*.pt")) or any(W.glob("no_vision_*.pt")):
        raise FileExistsError("Previous gates protected")
    orig=state()
    split,ix=ids("tune")
    c=data(split,"c")[ix].reshape(-1)
    off=np.array([l[0] for l in read(DATA/split/"objects.json")["parts"]])[c]
    y=gpu(data(split,"y")[ix]-off[:,None]).long()
    fold=np.zeros(len(c),int)
    rng=np.random.default_rng(42)
    for i in np.unique(c):
        use=rng.permutation(np.where(c==i)[0])
        fold[use]=np.arange(len(use))%3
    chunks=[b for j,b in batches("tune")]
    x,P,m=[torch.cat(g) for g in zip(*chunks)]
    del chunks
    score=P.gather(-1,y[:,:,None,None].expand(-1,-1,4,1)).squeeze(-1)
    saved={}
    for mode in MODES:
        a,b=(x,m) if mode=="four" else disable_visual(x,m)
        oof=torch.zeros_like(P[:,:,0])
        for f in range(3):
            train_idx=gpu(np.where(fold!=f)[0]).long()
            models=fit(a,score,b,train_idx,mode)
            for use in gpu(np.where(fold==f)[0]).long().split(32):
                oof[use]=mix(a[use],P[use],b[use],models)[0]
            print(mode,"fold",f,flush=True)
        fit(a,score,b,torch.arange(len(c),device="cuda"),mode,True)
        saved[mode]=oof.cpu().numpy()
    np.savez(CACHE/"tune_mix.npz",**saved,fold=fold)
    assert state()==orig
    dump(FIT,dict(prior=orig,weights={f.name:sha(f) for f in W.glob("*.pt")},
                  oof=sha(CACHE/"tune_mix.npz"),seeds=SEEDS,epochs=16,objects=len(ix)))


def check():
    rec=read(FIT)
    assert rec["prior"]==state() and rec["oof"]==sha(CACHE/"tune_mix.npz")
    assert all(sha(W/key)==val for key,val in rec["weights"].items())
    return sha(FIT)


@torch.no_grad()
def predict(stage):
    assert stage in ("review","test")
    nets={key:[] for key in MODES}
    weights=[]
    saved={key:[] for key in MODES}
    for key in MODES:
        for seed in SEEDS:
            net=network()
            net.load_state_dict(torch.load(W/f"{key}_{seed}.pt",map_location="cpu",weights_only=True))
            nets[key].append(net.eval())
    for j,(x,P,m) in batches(stage):
        for key in MODES:
            a,b=(x,m) if key=="four" else disable_visual(x,m)
            z,w=mix(a,P,b,nets[key])
            saved[key].append(z.cpu().numpy())
            if key=="four":
                weights.append(w.mean(1).cpu().numpy())
    np.savez(CACHE/f"{stage}_mix.npz",**{k:np.concatenate(v) for k,v in saved.items()},weights=np.concatenate(weights))
    print(stage,"mean weights",np.concatenate(weights).mean(0),flush=True)


if __name__=="__main__":
    setup()
    train()
