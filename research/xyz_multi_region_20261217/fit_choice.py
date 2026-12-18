"""Signed, normalized IoU regression. Only training labels enter optimization."""
import numpy as np
import torch
from torch import nn
from propose_labels import CACHE,HERE,WEIGHTS,MODEL,audit,TRACKS,gpu,read,sha,dump,setup,write
from gain_net import Regressor

SEEDS = (493,494,495)
FIT = HERE/"training.json"


def actions(stage):
    path = CACHE/(stage+"_actions.npz")
    meta = read(CACHE/(stage+"_actions.json"))
    assert sha(path)==meta["sha"] and meta["source"]==sha(MODEL)
    return np.load(path)


def train():
    setup()
    state = audit()
    if FIT.exists() or any(WEIGHTS.glob("gain_*.pt")):
        raise FileExistsError("Weights protected, use a new run folder.")
    with actions("train") as z:
        def get(key):
            return gpu(np.concatenate([z[t+"_"+key] for t in TRACKS]))
        x,g,b,idx = [get(key) for key in ("x","gain","bound","index")]
    assert torch.isfinite(x).all() and (b>0).all()
    summaries = []
    for i in range(1,6):
        y = g[idx[:,2]==i]
        summaries.append(dict(option=i,total=len(y),positive=int((y>0).sum()),negative=int((y<0).sum()),
                              zero=int((y==0).sum())))
    print("samples",tuple(x.shape),summaries,flush=True)
    y = 10*g/b
    sd,mu = torch.std_mean(x,dim=0)
    sd = sd.clamp_min(.001)
    x = ((x-mu)/sd).clamp(-6,6)
    logs,weights = [],{}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Regressor(x.shape[1]).cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.00012)
        for epoch in range(20):
            total = 0.
            for j in torch.randperm(len(y),device="cuda").split(2048):
                pred = net(x[j])
                loss = nn.functional.mse_loss(pred,y[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.)
                opt.step()
                total += loss.detach()*len(j)
            sched.step()
            assert torch.isfinite(total)
            logs.append(dict(seed=seed,epoch=epoch+1,loss=float(total)/len(x)))
        path = WEIGHTS/f"gain_{seed}.pt"
        with path.open("xb") as f:
            torch.save(dict(params=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
        weights[path.name] = sha(path)
        print(seed,logs[-1]["loss"],flush=True)
    write("gain_loss.csv",logs)
    dump(FIT,dict(prior=state,proposal=sha(MODEL),actions=sha(CACHE/"train_actions.json"),
                  dim=x.shape[1],summary=summaries,weights=weights,seeds=SEEDS,epochs=20))
    assert state==audit()


@torch.no_grad()
def estimate(x,bound):
    lock = read(FIT)
    assert lock["proposal"]==sha(MODEL)
    results = []
    for seed in SEEDS:
        path = WEIGHTS/f"gain_{seed}.pt"
        assert lock["weights"][path.name]==sha(path)
        obj = torch.load(path,map_location="cpu",weights_only=True)
        net = Regressor(x.shape[1]).eval()
        net.load_state_dict(obj["params"])
        pred = torch.cat([net(((m-obj["mu"])/obj["sd"]).clamp(-6,6)) for m in torch.from_numpy(x).split(8192)])
        results.append(pred.numpy().clip(-10.,10.)*bound*10.)  # percentage points
    return np.stack(results)


if __name__=="__main__":
    train()
