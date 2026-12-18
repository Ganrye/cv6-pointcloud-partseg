"""Reconstruct the frozen training path with same-class, self-excluded retrieval."""
from pathlib import Path
from types import SimpleNamespace
import sys,time
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent
CACHE = ROOT/"cache"
CACHE.mkdir(exist_ok=True)
PREV = ROOT.parent/"xyz_region_admission_20261217"
sys.path.insert(0,str(PREV))
from admission import fingerprint,read,sha,dump,BASE,DATA,data,TRACKS
from geometry import setup,gpu,PREV as SPATIAL
from build import OLD,CACHE as REF,load_networks,embed
from study import PLAN
from prepare import mirror,features
from mirror import patch
from methods import Experiment,retrieve,pool_size
from inputs import check

INPUT = CACHE/"train_fusion.npy"


@torch.no_grad()
def main():
    setup()
    state = fingerprint()
    assert read(SPATIAL/"cache/inputs.json")["hashes"]==check()
    if (CACHE/"input.json").exists():
        raise FileExistsError("Completed training input already exists")
    t = time.perf_counter()
    with np.load(REF/"train.npz") as z:
        ids,sim = z["ids"],z["sim"]
    cfg = read(PLAN)["configs"]["adaptive_presence_mirror"]
    x,c,y = (data("train",k) for k in ("x","c","y"))
    assert len(x)==12105 and (c[ids]==c[:,None]).all()
    assert (ids!=np.arange(len(x))[:,None]).all() and (np.diff(np.sort(ids,axis=1))>0).all()
    parts = read(DATA/"train/objects.json")["parts"]
    group = read(OLD/"lock.json")["grouped"]
    prior = np.load(SPATIAL/"cache/train_prob.npy",mmap_mode="r")
    dest = np.lib.format.open_memmap(INPUT,mode="w+",shape=prior.shape,dtype=np.float32)
    model,_ = load_networks(False)
    net = model.frozen.net.eval()
    assert cfg["mirror"]=="hybrid"
    for cat in range(16):
        ix = np.flatnonzero(c==cat)
        pos = np.full(len(x),-1,dtype=int)
        pos[ix] = np.arange(len(ix))
        members = pos[ids[ix]]
        pts = gpu(x[ix])
        lab = gpu(y[ix]).long()-parts[cat][0]
        # Keep only one class in device memory, with no on-disk embedding bank.
        bank = torch.empty(len(ix),2048,128,device="cuda",dtype=torch.float16)
        for j in range(0,len(ix),32):
            sl = slice(j,j+32)
            bank[sl] = features(net,pts[sl],gpu(c[ix[sl]]).long())
        for j in range(0,len(ix),8):
            sl = slice(j,j+8)
            u = pts[sl]
            query = embed(u,bank[sl],True)
            sims = gpu(sim[ix[sl]])
            n = int(pool_size(sims,cfg["retrieval"][0]).max())
            scores,labels = [],[]
            for k in range(0,n,4):
                ref = gpu(members[sl,k:min(k+4,n)]).long()
                key = embed(pts[ref],bank[ref],False)
                score,match = (query[:,None]@key.transpose(-1,-2)).max(-1)
                labels.append(lab[ref].gather(2,match))
                scores.append(score)
            vote = retrieve(torch.cat(scores,1),torch.cat(labels,1),sims[:,:n],cfg["retrieval"])
            pair,alpha = mirror(u)
            idx,w = patch(u,pair,alpha)
            view = SimpleNamespace(pair=pair,alpha=alpha[...,None],row=torch.arange(len(u),device="cuda")[:,None],
                   patch=idx,weights=w,n=len(u),p=gpu(prior[ix[sl]]),group=gpu(np.float32(group[cat])))
            fused = Experiment.reflect(view,Experiment.combine(view,vote,cfg["scale"]),cfg["mirror"])
            assert (fused.sum(-1)-1).abs().max()<2e-5
            dest[ix[sl]] = fused.cpu().numpy()
        del bank,pts,lab
        print(cat,len(ix),round(time.perf_counter()-t,1),flush=True)
    dest.flush()
    assert state==fingerprint()
    dump(CACHE/"input.json",dict(hashes=state,n=len(x),sha=sha(INPUT),self_excluded=True))


if __name__=="__main__":
    main()
