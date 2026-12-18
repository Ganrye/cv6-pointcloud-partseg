"""Train two direct regression losses on train only. Each seed uses an exclusive file."""
import csv
import torch
from torch import nn
import numpy as np
from gain_data import CACHE,ROOT,MODES,TRACKS,fingerprint,sha,setup,read,dump,gpu

WEIGHTS = ROOT/"weights"
TRAINED = ROOT/"training.json"
SEEDS = (493,494,495)
LOSSES = ("direct","scaled")
EPOCHS = 24


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dataset(stage):
    path = CACHE/(stage+".npz")
    manifest = read(CACHE/(stage+".json"))
    assert fingerprint()==manifest["hashes"] and sha(path)==manifest["sha"]
    return np.load(path)


class Regressor(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Dropout(.12),
                                    nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,x):
        return self.layers(x)[:,0]


def fit():
    setup()
    WEIGHTS.mkdir(exist_ok=True)
    initial = fingerprint()
    if TRAINED.exists() or any(WEIGHTS.glob("*.pt")):
        raise FileExistsError("Training output already exists. Use a new sibling experiment.")
    with dataset("train") as z:
        prefixes = [t+"_"+m+"_" for t in TRACKS for m in MODES]
        def joined(field):
            return gpu(np.concatenate([z[p+field] for p in prefixes]))
        x,y,s = map(joined,("x","gain","scale"))
        stats = {}
        for p in prefixes:
            target = z[p+"gain"]
            stats[p[:-1]] = dict(n=len(target),positive=int((target>0).sum()),negative=int((target<0).sum()),
                                zero=int((target==0).sum()),mean_pp=float(target.mean()*100))
    assert (y.abs()<=s+1e-6).all() and (s>0).all()
    sd,mu = torch.std_mean(x,dim=0)
    sd = sd.clamp_min(1e-4)
    x = ((x-mu)/sd).clamp(-6,6)
    print("data",tuple(x.shape),stats,flush=True)
    hashes,log = {},[]
    for method in LOSSES:
        # Both output a signed gain, never a class or vote probability.
        target = 100*y if method=="direct" else 10*y/s
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Regressor(x.size(1)).cuda()
            opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
            for epoch in range(EPOCHS):
                total = x.new_zeros(())
                for ids in torch.randperm(len(x),device=x.device).split(1024):
                    output = net(x[ids])
                    if method=="direct":
                        loss = nn.functional.smooth_l1_loss(output,target[ids],beta=.15)
                    else:
                        loss = nn.functional.mse_loss(output,target[ids])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step()
                    total += loss.detach()*len(ids)
                sched.step()
                assert total.isfinite()
                log.append(dict(method=method,seed=seed,epoch=epoch+1,loss=float(total)/len(x)))
            path = WEIGHTS/f"{method}_{seed}.pt"
            with path.open("xb") as f:
                torch.save(dict(params=net.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu(),method=method),f)
            hashes[path.name] = sha(path)
            print(path.name,log[-1]["loss"],flush=True)
    assert fingerprint()==initial
    write("loss.csv",log)
    dump(TRAINED,dict(previous=initial,hashes=hashes,seeds=SEEDS,epochs=EPOCHS,dim=x.size(1),stats=stats,
                     training_sha=read(CACHE/"train.json")["sha"]))


@torch.no_grad()
def estimate(x,s,method):
    lock = read(TRAINED)
    estimates = []
    for seed in SEEDS:
        path = WEIGHTS/f"{method}_{seed}.pt"
        assert sha(path)==lock["hashes"][path.name]
        net = Regressor(x.shape[1]).eval()
        bundle = torch.load(path,map_location="cpu",weights_only=True)
        assert bundle["method"]==method
        net.load_state_dict(bundle["params"])
        prediction = net(((torch.from_numpy(x)-bundle["mu"])/bundle["sd"]).clamp(-6,6)).numpy()
        estimates.append(prediction if method=="direct" else prediction*s*10)
    return np.stack(estimates)  # percentage points


if __name__=="__main__":
    fit()
