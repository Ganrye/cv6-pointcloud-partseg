"""Vote in a small mirrored patch. Preserve the previous axis, matches and mask."""
from build import CACHE, OLD, data, gpu, setup
import numpy as np
import torch


@torch.no_grad()
def patch(x,pair,alpha):
    # The original reflection across x or z changes one coordinate only.
    r = torch.arange(len(x),device=x.device)[:,None]
    other = x[r,pair]
    active = alpha>0
    span = ((other-x).abs()*active[...,None]).sum(1)
    axis = torch.where(span[:,0]>span[:,2],0,2)
    dim = axis[:,None,None].expand(-1,x.shape[1],1)
    mid = ((x+other)*.5).gather(2,dim).squeeze(2)
    center = mid.masked_fill(~active,float("nan")).cpu().nanmedian(1).values.nan_to_num().to(x.device)
    reflected = x.scatter(2,dim,2*center[:,None,None]-x.gather(2,dim))
    dist,idx = torch.cdist(reflected,x).topk(6,largest=False)
    # Adapt bandwidth to local point density. Restrict to the opposite side.
    h = x.gather(2,dim).squeeze(2)-center[:,None]
    valid = (h[r[:,:,None],idx]*h[...,None]<0)&active[...,None]
    sigma = (.50*dist[...,5:]).clamp_min(.003)
    weights = torch.exp(-.5*(dist/sigma).square())*valid
    weights = weights/weights.sum(2,True).clamp_min(1e-9)
    return idx.short(),weights.half()


def main():
    setup()
    for split in ("val","test"):
        x = data(split,"x")
        with np.load(OLD/"cache"/(split+".npz")) as z:
            pair,alpha = z["pair"],z["alpha"]
        chunks = []
        for j in range(0,len(x),16):
            sl = slice(j,j+16)
            idx,w = patch(gpu(x[sl]),gpu(pair[sl]).long(),gpu(alpha[sl]))
            chunks.append((idx.cpu().numpy(),w.cpu().numpy()))
        np.savez(CACHE/(split+"_mirror.npz"),idx=np.concatenate([a for a,_ in chunks]),
                 w=np.concatenate([b for _,b in chunks]))
        print(split,"mirror patches saved")


if __name__=="__main__":
    main()
