"""Train the same five-output MLP with and without rare-positive weighting."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from targets import ROOT,WEIGHTS,CACHE,SEEDS,TRACKS,actions,write,read,dump,sha,prior,truth

FIT = ROOT/"training.json"
MODES = ("weighted","plain")
EPOCHS = 20


class Multi(nn.Module):
    def __init__(self,width=98):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Dropout(.12),
                                    nn.Linear(96,48),nn.SiLU())
        # Five independent linear readouts in one matrix.
        self.heads = nn.Linear(48,5)

    def forward(self,x):
        return self.heads(self.shared(x))


def scales(bound,k):
    return np.column_stack([bound,np.minimum(1.,bound*k)]).astype("float32")


def make_weights(y,novel,weighted):
    w = torch.ones_like(y)
    # A recovery or a first false addition is impossible without a novel label.
    w[:,2:4] = novel.float()[:,None]
    if weighted:
        w[:,0] += .25*(y[:,0]>0)+1.25*((y[:,0]>0)&(y[:,1]>0))+2.5*y[:,2]*(y[:,0]>0)
        w[:,1] += 2*(y[:,1]>0)+3*y[:,2]
        w[:,2] *= 1+5*y[:,2]
    return w/w.mean(0).clamp_min(1e-7)


def loss_terms(out,y,w):
    reg = F.mse_loss(out[:,:2],y[:,:2],reduction="none")
    cls = F.binary_cross_entropy_with_logits(out[:,2:],y[:,2:],reduction="none")
    return (torch.cat((reg,cls),1)*w).mean(0)


def train():
    if FIT.exists() or any(WEIGHTS.glob("*.pt")):
        raise FileExistsError("Use a fresh experiment directory. Weights protected.")
    meta = read(ROOT/"labels.json")
    assert meta["prior"]==prior() and meta["sha"]==sha(CACHE/"train_labels.npz")
    assert meta["source"]==sha(ROOT/"targets.py")
    _,k,_ = truth("train")
    with actions("train") as z,np.load(CACHE/"train_labels.npz") as ref:
        x = torch.from_numpy(np.concatenate([z[t+"_x"] for t in TRACKS]))
        scale = np.concatenate([scales(z[t+"_bound"],k[z[t+"_index"][:,0]]) for t in TRACKS])
        y = torch.from_numpy(np.concatenate([ref[t] for t in TRACKS]))
    y[:,:2] *= 10/torch.from_numpy(scale)
    assert y[:,:2].abs().max()<=10.001 and x.isfinite().all()
    novel = x[:,4]>0
    sd,mu = torch.std_mean(x,dim=0)
    sd = sd.clamp_min(.001)
    x = ((x-mu)/sd).clamp(-6,6)
    coeff = torch.tensor([1.,4.,6.,6.,40.])
    logs,weights = [],{}
    for mode in MODES:
        w = make_weights(y,novel,mode=="weighted")
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Multi(x.shape[1])
            opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00012)
            for epoch in range(EPOCHS):
                total = torch.zeros(5)
                for j in torch.randperm(len(x)).split(2048):
                    terms = loss_terms(net(x[j]),y[j],w[j])
                    opt.zero_grad(set_to_none=True)
                    terms.dot(coeff).backward()
                    nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step()
                    total += terms.detach()*len(j)
                schedule.step()
                assert total.isfinite().all()
                logs.append(dict(mode=mode,seed=seed,epoch=epoch+1,
                                 **dict(zip(meta["fields"],(total/len(x)).tolist()))))
            path = WEIGHTS/f"{mode}_{seed}.pt"
            with path.open("xb") as f:
                torch.save(dict(model=net.state_dict(),mu=mu,sd=sd),f)
            weights[path.name] = sha(path)
            print(logs[-1],flush=True)
    assert prior()==meta["prior"]
    write("loss.csv",logs)
    dump(FIT,dict(labels=sha(ROOT/"labels.json"),weights=weights,source=sha(ROOT/"train.py"),
                  seeds=SEEDS,epochs=EPOCHS,coeff=coeff.tolist(),n=len(y),torch=str(torch.__version__)))


def validate():
    lock = read(FIT)
    assert lock["labels"]==sha(ROOT/"labels.json") and lock["source"]==sha(ROOT/"train.py")
    assert read(ROOT/"labels.json")["prior"]==prior()
    assert all(sha(WEIGHTS/key)==value for key,value in lock["weights"].items())
    return sha(FIT)


@torch.no_grad()
def infer(x,scale,mode):
    outputs = []
    for seed in SEEDS:
        obj = torch.load(WEIGHTS/f"{mode}_{seed}.pt",map_location="cpu",weights_only=True)
        net = Multi(x.shape[1]).eval()
        net.load_state_dict(obj["model"])
        result = torch.cat([net(((b-obj["mu"])/obj["sd"]).clamp(-6,6))
                            for b in torch.from_numpy(x).split(8192)])
        result[:,:2] = result[:,:2].clamp(-10,10)*10*torch.from_numpy(scale)
        # Undo the training odds multiplier before averaging probabilities.
        if mode=="weighted":
            result[:,2] -= float(np.log(6.))
        result[:,2:] = result[:,2:].sigmoid()
        result[x[:,4]==0,2:4] = 0
        assert result.isfinite().all()
        outputs.append(result.numpy())
    return np.stack(outputs)


if __name__=="__main__":
    train()
