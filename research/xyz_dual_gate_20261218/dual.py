"""Multi-task gate for fixed XYZ region actions. No writes to upstream models."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent/"xyz_multi_region_20261217"
sys.path.insert(0,str(PRIOR))
from propose_labels import TRACKS,read,sha,dump,audit,gpu,setup
from actions import alternatives,load_fields,OPTIONS
from fit_choice import actions,SEEDS
from verify_gain import truth

CACHE = ROOT/"cache"
WEIGHTS = ROOT/"weights"
for folder in (CACHE,WEIGHTS):
    folder.mkdir(exist_ok=True)
FIT = ROOT/"training.json"
BCE_WEIGHT = 40.


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def state():
    saved = read(PRIOR/"verified.json")
    assert saved["previous"]==audit()
    assert all(sha(PRIOR/"weights"/name)==v for name,v in saved["new"].items())
    assert sha(PRIOR/"selection.json")==saved["selection"]
    return dict(parent=sha(PRIOR/"verified.json"),hashes=saved["new"],upstream=saved["previous"],
                actions=sha(PRIOR/"cache/train_actions.json"))


def net_correct(before,after,region,y):
    delta = (after==y).long()-(before==y).long()
    return delta.new_zeros(len(y),33).scatter_add_(1,region,delta)[:,:32]


@torch.no_grad()
def targets():
    # Reconstruct only train actions and count true corrected minus damaged
    # samples within each patch. Never label a tie as a positive example.
    f = load_fields("train")
    _,k,y = truth("train")
    result = {}
    with actions("train") as z:
        for t in TRACKS:
            all_delta = np.zeros((len(k),32,6),dtype=np.int16)
            for start in range(0,len(k),256):
                sl = slice(start,start+256)
                slots = gpu(f["slots"][sl]).long()
                shape = gpu(f[t+"shape"][sl]).long()
                legacy = gpu(f[t+"geometry"][sl]).long()
                labels = gpu(y[sl]).long()
                for a,d in enumerate(alternatives(gpu(f["out"][sl]),slots,gpu(k[sl]).long(),shape,legacy),1):
                    all_delta[sl,:,a] = net_correct(shape,d,slots//8,labels).cpu().numpy()
            i,j,a = z[t+"_index"].T
            result[t] = all_delta[i,j,a]
    return result


class Dual(nn.Module):
    def __init__(self,width=98):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Dropout(.12),
                                    nn.Linear(96,48),nn.SiLU())
        self.gain = nn.Linear(48,1)
        self.correct = nn.Linear(48,1)

    def forward(self,x):
        h = self.shared(x)
        return self.gain(h)[:,0],self.correct(h)[:,0]


def train():
    setup()
    if FIT.exists() or any(WEIGHTS.glob("*.pt")):
        raise FileExistsError("This folder already contains a trained model.")
    original = state()
    net = targets()
    np.savez(CACHE/"net_points.npz",**net)
    with actions("train") as z:
        def join(key):
            return gpu(np.concatenate([z[t+"_"+key] for t in TRACKS]))
        x,g,b,idx = [join(key) for key in ("x","gain","bound","index")]
    delta = gpu(np.concatenate([net[t] for t in TRACKS]))
    flag = (delta>0).float()
    y = 10*g/b
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    summary = []
    for a,option in enumerate(OPTIONS,1):
        mask = idx[:,2]==a
        summary.append(dict(option=option,total=int(mask.sum()),positive=int((mask&(delta>0)).sum()),
                            ties=int((mask&(delta==0)).sum()),negative=int((mask&(delta<0)).sum()),
                            disagree=int((mask&((delta>0)!=(g>0))).sum())))
    write("labels.csv",summary)
    print("actions",len(x),"net positive",int(flag.sum()),"different from gain sign",
          int(((delta>0)!=(g>0)).sum()),flush=True)
    sd,mu = torch.std_mean(x,dim=0)
    sd = sd.clamp_min(.001)
    x = ((x-mu)/sd).clamp(-6,6)
    history,hashes = [],{}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Dual(x.shape[1]).cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.00012)
        for epoch in range(20):
            total = x.new_zeros(2)
            model.train()
            for j in torch.randperm(len(x),device=x.device).split(2048):
                gain,logits = model(x[j])
                mse = F.mse_loss(gain,y[j])
                bce = F.binary_cross_entropy_with_logits(logits,flag[j])
                opt.zero_grad(set_to_none=True)
                (mse+BCE_WEIGHT*bce).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                total += torch.stack([mse.detach(),bce.detach()])*len(j)
            scheduler.step()
            assert total.isfinite().all()
            history.append(dict(seed=seed,epoch=epoch+1,mse=float(total[0])/len(x),bce=float(total[1])/len(x)))
        path = WEIGHTS/f"dual_{seed}.pt"
        with path.open("xb") as f:
            torch.save(dict(params=model.cpu().state_dict(),mu=mu.cpu(),sd=sd.cpu()),f)
        hashes[path.name] = sha(path)
        print(history[-1],flush=True)
    assert state()==original
    write("loss.csv",history)
    dump(FIT,dict(prior=original,weights=hashes,seeds=SEEDS,epochs=20,bce_weight=BCE_WEIGHT,
                  dim=x.shape[1],actions=len(x),labels=sha(CACHE/"net_points.npz")))


@torch.no_grad()
def predict(x,bound):
    lock = read(FIT)
    probs,gains = [],[]
    for seed in SEEDS:
        path = WEIGHTS/f"dual_{seed}.pt"
        assert sha(path)==lock["weights"][path.name]
        obj = torch.load(path,map_location="cpu",weights_only=True)
        model = Dual(x.shape[1]).eval()
        model.load_state_dict(obj["params"])
        blocks = [model(((m-obj["mu"])/obj["sd"]).clamp(-6,6)) for m in torch.from_numpy(x).split(8192)]
        g,p = [torch.cat(v) for v in zip(*blocks)]
        gains.append(g.numpy().clip(-10,10)*bound*10)  # percentage points
        probs.append(p.sigmoid().numpy())
    return np.stack(gains),np.stack(probs)


if __name__=="__main__":
    train()
