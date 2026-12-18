"""Build soft part candidates on distinct samples, without reading ground truth."""
from inputs import CACHE,OLD,DATA,setup,gpu,read,check,data,dump
import numpy as np
import torch
import sys

K = 64
BASE_POINT = 3
BASE_PART = 9


def unique_indices(src):
    # Stable: the first sample represents every copy of its original point.
    s,order = src.sort(dim=1,stable=True)
    # scatter_reduce is avoided for reproducibility on CUDA.
    flag = torch.ones_like(s,dtype=torch.bool)
    flag[:,1:] = s[:,1:]!=s[:,:-1]
    rank = flag.long().cumsum(1)-1
    inverse = rank.gather(1,order.argsort(1))
    first = torch.where(flag,order,src.size(1))
    # Pack unique indices in source-index order.
    key = (~flag).long()*src.size(1)+torch.arange(src.size(1),device=src.device)
    packed = first.gather(1,key.argsort(1))
    return packed,inverse


def connected(adjacency):
    # At most 63 edges in a shortest path for 64 nodes.
    reach = adjacency.float()
    for _ in range((reach.shape[-1]-1).bit_length()):
        reach = (reach@reach>0).float()
    return reach


def extract(x,p,src):
    device = x.device
    count,n,_ = x.shape
    packed,inverse = unique_indices(src)
    valid = packed<n
    if int(valid.sum(1).min())<K:
        raise ValueError("Need 64 distinct source points.")
    batch = torch.arange(count,device=device)[:,None]
    rep = packed.clamp_max(n-1)
    ux = x[batch,rep]
    up = p[batch,rep]*valid[...,None]
    winners = p.argmax(-1)
    hard = torch.zeros(count,6,device=device).scatter_add_(1,winners,torch.ones_like(p[...,0]))
    mass = p.sum(1)
    val,idx = up.transpose(1,2).topk(K,dim=-1)
    ids = batch[:,:,None]
    pos = ux[ids,idx]
    local = up[ids,idx]
    part = torch.arange(6,device=device)[None,:,None,None]
    other = local.masked_fill(part==torch.arange(6,device=device),0).amax(3)
    # Nearest distinct physical samples, not entries of the resampled array.
    dist = torch.cdist(pos.reshape(count,-1,3),ux).view(count,6,K,n)
    dist.masked_fill_(~valid[:,None,None,:],torch.inf)
    dist.scatter_(3,idx[...,None],torch.inf)
    d,nn = dist.topk(16,largest=False)
    del dist
    support = up[ids[...,None],nn,part]
    # A part's strongest 64 distinct points are connected at local 8-NN scale.
    active = val>=torch.maximum(.3*val[...,:1],val.new_tensor(.025))
    pair = torch.cdist(pos,pos)
    radius = d[...,7]
    edges = pair<=torch.minimum(radius[...,None],radius[...,None,:])+1e-6
    edges &= active[...,None]&active[...,None,:]
    edges.diagonal(dim1=-2,dim2=-1).copy_(active)
    reach = connected(edges)
    size = reach.sum(3)
    mean_score = (reach@val[...,None]).squeeze(-1)/size.clamp_min(1)
    degree = (edges.sum(3)-active.long()).float()
    # PCA of the largest supported connected component per part.
    largest = size.argmax(2)
    mask = reach.gather(2,largest[:,:,None,None].expand(-1,-1,1,K)).squeeze(2)
    weights = mask/mask.sum(-1,True).clamp_min(1)
    center = (weights[...,None]*pos).sum(2)
    rel = pos-center[:,:,None]
    cov = (rel*weights[...,None]).transpose(-2,-1)@rel
    eig = torch.linalg.eigvalsh(cov.cpu()).to(device).clamp_min(0)
    ratio = eig/eig[...,2:].clamp_min(1e-8)
    a = active.sum(2).float()
    biggest = size.amax(2)
    point = torch.stack([val,other,val-other,
                         support[...,:4].mean(-1),support.mean(-1),support.amax(-1),
                         (support>.2).float().mean(-1),radius,d[...,15],
                         size.log1p(),degree,mean_score,mask,rel.norm(dim=-1),
                         *pos.unbind(-1)],-1)
    obj = torch.stack([hard.log1p(),mass.log1p(),val[...,0],val[...,3],val[...,15],
                       val[...,31],val[...,63],val.mean(-1),a.log1p(),
                       biggest.log1p(),biggest/a.clamp_min(1),degree.mean(-1),
                       (size==1).float().mean(-1),eig.sum(2).sqrt(),
                       1-ratio[...,1],ratio[...,1]-ratio[...,0],ratio[...,0],
                       *center.unbind(-1)],-1)
    original = rep[ids,idx]
    return dict(obj=obj,point=point,original=original.short(),index=idx.short(),inverse=inverse.short())


@torch.no_grad()
def run(split):
    setup()
    assert split in ("train","val","test")
    initial = check()
    if split=="train":
        assert read(CACHE/"inputs.json")["hashes"]==initial
        prob = np.load(CACHE/"train_prob.npy",mmap_mode="r")
    else:
        with np.load(OLD/"cache"/(split+".npz")) as z:
            prob = z["base"]
    x,src = data(split,"x"),data(split,"src")
    output = {}
    for j in range(0,len(x),24):
        sl = slice(j,j+24)
        result = extract(gpu(x[sl]),gpu(prob[sl]),gpu(src[sl]).long())
        for name,z in result.items():
            if z.is_floating_point():
                assert torch.isfinite(z).all()
            output.setdefault(name,[]).append(z.cpu().numpy())
        if j%2400==0:
            print(split,j,flush=True)
    assert initial==check()
    np.savez(CACHE/(split+"_features.npz"),**{k:np.concatenate(v) for k,v in output.items()})
    print(split,len(x),"features complete",flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
