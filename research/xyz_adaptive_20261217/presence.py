"""Train an object/part presence classifier on train only, excluding self retrieval."""
from build import CACHE, DATA, data, gpu, read, setup
import torch
import torch.nn.functional as F
import numpy as np

PATH = CACHE/"presence.pt"


def signals(split):
    with np.load(CACHE/(split+".npz")) as z:
        stats,ids,sim = z["stats"],z["ids"],z["sim"]
    c = data(split,"c")
    tc = data("train","c")
    assert (tc[ids]==c[:,None]).all() and (np.diff(np.sort(ids),axis=1)>0).all()
    if split=="train":
        assert (ids!=np.arange(len(ids))[:,None]).all()
    counts = np.load(CACHE/"train.npz")["counts"]
    ref = counts[ids]
    parts = np.array([p+[-1]*(6-len(p)) for p in read(DATA/split/"objects.json")["parts"]])[c]
    cols = [stats,np.eye(50,dtype=np.float32)[parts]]
    for k in (5,20):
        w = np.exp(30*(sim[:,:k]-sim[:,:1]))[...,None]
        w = w/w.sum(1,keepdims=True)
        cols.append(np.stack([(w*(ref[:,:k]>0)).sum(1),(w*np.log1p(ref[:,:k])).sum(1)],-1))
    return gpu(np.concatenate(cols,2)).float(),gpu(parts>=0)


def head(width):
    return torch.nn.Sequential(torch.nn.Linear(width,32),torch.nn.SiLU(),torch.nn.Linear(32,1)).cuda()


def fit():
    if PATH.exists():
        raise FileExistsError("This run already contains a presence head.")
    setup()
    x,legal = signals("train")
    y = gpu(np.load(CACHE/"train.npz")["counts"]>0).float()[legal]
    x = x[legal]
    mu,sd = x.mean(0),x.std(0).clamp_min(.1)
    x = ((x-mu)/sd).clamp(-8,8)
    states = []
    for seed in (493,494,495):
        torch.manual_seed(seed)
        m = head(x.shape[-1])
        opt = torch.optim.AdamW(m.parameters(),lr=.003)
        for epoch in range(24):
            for idx in torch.randperm(len(x),device="cuda").split(1024):
                z = m(x[idx]).flatten()
                loss = F.binary_cross_entropy_with_logits(z,y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        assert torch.isfinite(loss)
        states.append(m.cpu().state_dict())
    with PATH.open("xb") as f:
        torch.save(dict(mu=mu.cpu(),sd=sd.cpu(),states=states),f)
    print("fit train parts",len(y),"absent",int((y==0).sum()))


@torch.no_grad()
def infer(split):
    x,legal = signals(split)
    state = torch.load(PATH,weights_only=True,map_location="cuda")
    x = ((x-state["mu"])/state["sd"]).clamp(-8,8)
    m = head(x.shape[-1])
    estimates = []
    for s in state["states"]:
        m.load_state_dict(s)
        estimates.append(m(x).squeeze(-1).sigmoid())
    return torch.stack(estimates).mean(0)*legal


if __name__=="__main__":
    fit()
