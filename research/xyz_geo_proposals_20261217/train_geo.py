"""Train a stand-alone XYZ patch classifier. Only train annotations are used."""
from geometry import BANK,PREV,DATA,read,data,setup,dump,gpu,original,sha
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import time

SEEDS = (493,494,495)
WEIGHTS = [BANK/f"patch_{seed}.pt" for seed in SEEDS]


def array(split,key):
    return np.load(BANK/f"{split}_{key}.npy",mmap_mode="r")


def parts(split):
    p = read(DATA/split/"objects.json")["parts"]
    return np.array([a[0] for a in p]),np.array([len(a) for a in p])


class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu",torch.zeros(64))
        self.register_buffer("sd",torch.ones(64))
        self.points = nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.area = nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.global_net = nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Dropout(.1))
        self.head = nn.Sequential(nn.Linear(208,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,6))

    def forward(self,x,c,k):
        x = ((x.float()-self.mu)/self.sd).clamp(-6,6)
        label = F.one_hot(c,16).float()[:,None,None].expand(-1,x.size(1),x.size(2),-1)
        p = self.points(torch.cat([x,label],-1))
        region = self.area(torch.cat([p.amax(2),p.mean(2)],-1))
        obj = self.global_net(torch.cat([region.amax(1),region.mean(1)],-1))
        out = self.head(torch.cat([p,region[:,:,None].expand_as(p),obj[:,None,None].expand_as(p),label],-1))
        return out.masked_fill(torch.arange(6,device=x.device)>=k[:,None,None,None],-1e4)


def main():
    setup()
    initial = original()
    assert initial==read(BANK/"train.json")["hashes"]
    if any(p.exists() for p in WEIGHTS):
        raise FileExistsError("Existing checkpoint protected. Train in a fresh research folder.")
    feat = gpu(array("train","geometry_feat"))
    ix = array("train","geometry_idx").reshape(len(feat),-1)
    src = np.take_along_axis(array("train","packed"),ix,1)
    cls = data("train","c")
    off,num = parts("train")
    y = np.take_along_axis(data("train","y"),src,1)-off[cls,None]
    target = gpu(y).long()
    c,k = gpu(cls).long(),gpu(num[cls]).long()
    assert (target>=0).all() and (target<k[:,None]).all()
    counts = torch.zeros(len(c),6,device="cuda").scatter_add_(1,target,torch.ones_like(target,dtype=torch.float))
    w = (48/counts.gather(1,target)).clamp(1,9).pow(.25)
    sd,mu = torch.std_mean(feat[::4].float(),(0,1,2))
    start = time.perf_counter()
    for seed,path in zip(SEEDS,WEIGHTS):
        torch.manual_seed(seed)
        net = PatchModel().cuda()
        net.mu.copy_(mu)
        net.sd.copy_(sd.clamp_min(.001))
        opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
        epochs = 24
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
        for epoch in range(epochs):
            total = 0.
            for ids in torch.randperm(len(c),device="cuda").split(96):
                logits = net(feat[ids],c[ids],k[ids])
                loss = F.cross_entropy(logits.reshape(-1,6),target[ids].flatten(),reduction="none")
                loss = (loss*w[ids].flatten()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total = total+loss.detach()*len(ids)
            sched.step()
            assert torch.isfinite(total)
            if epoch in (0,5,11,17,23):
                print(seed,epoch+1,round(float(total)/len(c),5),round(time.perf_counter()-start,1),flush=True)
        with path.open("xb") as f:
            torch.save(net.cpu().state_dict(),f)
    assert original()==initial
    dump(BANK/"trained.json",dict(hashes=initial,seeds=SEEDS,epochs=epochs,
                                 weights={p.name:sha(p) for p in WEIGHTS}))


@torch.no_grad()
def predict(split,ids,mode):
    lock = read(BANK/"trained.json")
    cls = data(split,"c")[ids]
    c,k = gpu(cls).long(),gpu(parts(split)[1][cls]).long()
    x = gpu(array(split,mode+"_feat")[ids])
    preds = []
    net = PatchModel().cuda().eval()
    for path in WEIGHTS:
        assert sha(path)==lock["weights"][path.name]
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        z = torch.cat([net(x[j:j+96],c[j:j+96],k[j:j+96]).softmax(-1) for j in range(0,len(c),96)])
        preds.append(z)
    return torch.stack(preds).mean(0)


if __name__=="__main__":
    main()
