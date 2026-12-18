"""Geometry-only region proposals and multiscale descriptors.
No network, object category, class probabilities or labels are inputs to propose().
"""
from pathlib import Path
import sys
import time
HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"xyz_structure_20261217"
sys.path.insert(0,str(PREV))
from inputs import BASE,DATA,data,check,read,dump,setup,sha,gpu
from regions import unique_indices
import numpy as np
import torch

BANK = HERE/"cache"
BANK.mkdir(exist_ok=True)
AREAS,WIDTH = 32,8
MODES = ("geometry","uniform","random")


def original():
    state = check()
    previous = read(PREV/"selection.json")
    assert state==previous["hashes"]
    for name,digest in previous["models"].items():
        assert sha(PREV/"cache"/name)==digest
    return {**state,**previous["models"]}


def moments(offset,radius):
    """Unweighted local covariance invariants and normalized centroid shift."""
    t = offset/radius.clamp_min(1e-5)[...,None,None]
    shift = t.mean(-2)
    u = t-shift[...,None,:]
    cov = u.transpose(-1,-2)@u/u.size(-2)
    trace = cov.diagonal(dim1=-1,dim2=-2).sum(-1).clamp_min(1e-6)
    shape = cov/trace[...,None,None]
    # 1 on a line, 0 on an isotropic 3-D ball.
    linear = ((3*shape.square().sum((-1,-2))-1)*.5).clamp(0,1)
    center = shift.norm(dim=-1)
    return linear,center,torch.cat((shift,shape.flatten(-2),linear[...,None],center[...,None],
                                   trace[...,None],radius[...,None]),-1)


def propose(xyz,src,modes=MODES,seed=42):
    """Generate 32 patches of eight unique source points and a reverse map."""
    b,n,_ = xyz.shape
    device = xyz.device
    row = torch.arange(b,device=device)[:,None]
    packed,inv = unique_indices(src)
    valid = packed<n
    if int(valid.sum(1).min())<AREAS*WIDTH+WIDTH:
        raise ValueError("Too few distinct source points")
    x = xyz[row,packed.clamp_max(n-1)]
    d = torch.cdist(x,x)
    d.masked_fill_(~valid[:,None,:],float("inf"))
    d.diagonal(dim1=1,dim2=2).fill_(float("inf"))
    values,nn = d.topk(48,largest=False)
    lo,hi = xyz.amin(1,True),xyz.amax(1,True)
    normalized = 2*(x-lo)/(hi-lo).clamp_min(.01)-1
    offset = x[row[:,:,None],nn]-x[:,:,None]
    desc = [x,normalized,normalized.abs(),x.norm(dim=-1,keepdim=True)]
    salience = torch.zeros_like(x[...,0])
    for k in (8,20,48):
        radius = values[...,k-1]
        line,boundary,block = moments(offset[:,:,:k],radius)
        desc.append(block)
        salience += (.55*line+.45*boundary)/3
    scale = values[...,7].masked_fill(~valid,float("nan")).cpu().nanmedian(1).values.to(device)
    density = (values[...,7]/scale[:,None].clamp_min(.001)).clamp(0,3)
    salience += .12*density
    desc += [density[...,None],salience[...,None]]
    features = torch.cat(desc,-1)
    # Favor thin, protruding or relatively sparse surface patches, while
    # repelling new centers from visited locations. Never use predictions here.
    batches = {}
    for mode in modes:
        remaining = valid.clone()
        spread = x.norm(dim=-1)
        if mode=="random":
            generator = torch.Generator(device=device).manual_seed(seed)
            random_order = torch.rand(b,n,device=device,generator=generator)
        chunks = []
        for r in range(AREAS):
            if mode=="geometry":
                score = (.18+salience).square()*spread
            elif mode=="uniform":
                score = spread
            elif mode=="random":
                score = random_order
            else:
                raise ValueError(mode)
            anchor = score.masked_fill(~remaining,-1).argmax(1,keepdim=True)
            distance = d[row,anchor].squeeze(1)
            distance.scatter_(1,anchor,0.)
            if r==0:
                spread = distance
            else:
                spread = torch.minimum(spread,distance)
            # Reserve the anchor even if distinct indices coincide spatially.
            remaining.scatter_(1,anchor,False)
            near = distance.masked_fill(~remaining,float("inf")).topk(WIDTH-1,largest=False).indices
            remaining.scatter_(1,near,False)
            chunks.append(torch.cat([anchor,near],1))
        index = torch.stack(chunks,1)
        points = features[row[:,:,None],index]
        relative = points[...,:3]-points[:,:,:1,:3]
        points = torch.cat([points,relative,relative.norm(dim=-1,keepdim=True)],-1)
        assert torch.isfinite(points).all()
        assert (index.flatten(1).sort(1).values.diff(dim=1)>0).all()
        batches[mode] = (index,points)
    return packed,inv,batches


@torch.no_grad()
def build(split):
    setup()
    assert split in ("train","val","test")
    x,src = data(split,"x"),data(split,"src")
    hashes = original()
    start = time.perf_counter()
    modes = MODES[:1] if split=="train" else MODES
    files = {}
    for j in range(0,len(x),16):
        sl = slice(j,j+16)
        packed,inv,proposals = propose(gpu(x[sl]),gpu(src[sl]).long(),modes,seed=42+j)
        arrays = dict(packed=packed.short(),inverse=inv.short())
        for mode,(idx,points) in proposals.items():
            arrays[mode+"_idx"] = idx.short()
            arrays[mode+"_feat"] = points.half()
        for key,v in arrays.items():
            batch = v.cpu().numpy()
            if not j:
                files[key] = np.lib.format.open_memmap(BANK/f"{split}_{key}.npy",mode="w+",
                    dtype=batch.dtype,shape=(len(x),*batch.shape[1:]))
            files[key][sl] = batch
        if j%1600==0:
            print(split,j,round(time.perf_counter()-start,1),flush=True)
    for dest in files.values():
        dest.flush()
    assert original()==hashes
    dump(BANK/f"{split}.json",dict(n=len(x),modes=modes,hashes=hashes))
    print(split,"done",round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    for name in sys.argv[1:]:
        build(name)
