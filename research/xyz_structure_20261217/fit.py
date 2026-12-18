"""Train paired point-correctness and part-presence heads using only train."""
from inputs import CACHE,check,data,DATA,gpu,read,setup,dump,sha
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

VARIANTS = ("prob","local","graph","shape")
SEEDS = (493,494,495)
LIMIT = 256


def features(split,prepared=None,ids=None):
    if prepared is None:
        with np.load(CACHE/(split+"_features.npz")) as z:
            obj,point = gpu(z["obj"]),gpu(z["point"])
            fields = {k:gpu(z[k]).long() for k in ("original","inverse","index")}
        classes = data(split,"c")
    else:
        obj,point = prepared["obj"],prepared["point"]
        fields = {k:prepared[k].long() for k in ("original","inverse","index")}
        classes = data(split,"c")[ids]
    allowed = read(DATA/split/"objects.json")["parts"]
    labels = gpu(np.array([p+[-1]*(6-len(p)) for p in allowed])[classes]).long()
    # Selection uses predicted occupancy only. Include parts with no predicted label.
    mask = (labels>=0)&(obj[...,0]<np.log1p(LIMIT+.5))
    i,j = mask.nonzero(as_tuple=True)
    return obj[i,j],point[i,j],labels[i,j],i,j,fields


def masked(obj,point,variant):
    assert variant in VARIANTS
    obj,point = obj.clone(),point.clone()
    if variant!="shape":
        obj[:,13:] = 0
    if variant in ("local","prob"):
        obj[:,9:] = 0
        point[...,9:14] = 0
    if variant=="prob":
        point[...,3:] = 0
    return obj,point


class Region(nn.Module):
    def __init__(self):
        super().__init__()
        self.part = nn.Sequential(nn.Linear(70,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.local = nn.Sequential(nn.Linear(17,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
        self.presence = nn.Sequential(nn.Linear(72,24),nn.SiLU(),nn.Linear(24,1))
        self.score = nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,obj,point):
        u,v = self.part(obj),self.local(point)
        s = self.presence(torch.cat((u,v.mean(1),v.amax(1)),1))
        q = self.score(torch.cat([u[:,None].expand(-1,v.size(1),-1),v],2))
        return s[:,0],q[:,:,0]


def normalize(obj,point,lab,stats):
    a,b,c,d = stats
    o = torch.cat([((obj-a)/b).clamp(-6,6),F.one_hot(lab,50).float()],1)
    return o,((point-c)/d).clamp(-6,6)


def train():
    setup()
    initial = check()
    paths = [CACHE/(v+".pt") for v in VARIANTS]
    if any(path.exists() for path in paths):
        raise FileExistsError("Stored weights protected. Use a new run directory to refit.")
    obj,point,lab,i,j,fields = features("train")
    truth = gpu(data("train","y")).long()
    target = (truth[i[:,None],fields["original"][i,j]]==lab[:,None]).float()
    present = (truth[i]==lab[:,None]).any(1).float()
    assert (target.any(1)<=present.bool()).all()
    stats = [obj.mean(0),obj.std(0).clamp_min(.005),point.mean((0,1)),point.std((0,1)).clamp_min(.005)]
    obj,point = normalize(obj,point,lab,stats)
    print("train candidate parts",len(i),"present",int(present.sum()),flush=True)
    for v,path in zip(VARIANTS,paths):
        # Mask only numeric features, retaining the same part encoding across arms.
        o,x = masked(obj[:,:20],point,v)
        o = torch.cat([o,obj[:,20:]],1)
        states = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Region().cuda()
            opt = torch.optim.AdamW(net.parameters(),lr=.003)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,eta_min=.00025)
            for epoch in range(18):
                for idx in torch.randperm(len(i),device="cuda").split(384):
                    s,q = net(o[idx],x[idx])
                    loss = F.binary_cross_entropy_with_logits(q,target[idx])
                    loss += .25*F.binary_cross_entropy_with_logits(s,present[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                scheduler.step()
            assert loss.isfinite()
            states.append(net.cpu().state_dict())
            print(v,seed,float(loss.detach()),flush=True)
        with path.open("xb") as f:
            torch.save(dict(states=states,stats=[a.cpu() for a in stats]),f)
    assert initial==check()
    dump(CACHE/"fit.json",dict(before=initial,models={p.name:sha(p) for p in paths},
                              seeds=SEEDS,parts=len(i),present=int(present.sum())))


@torch.no_grad()
def predict(variant,obj,point,lab):
    path = CACHE/(variant+".pt")
    assert sha(path)==read(CACHE/"fit.json")["models"][path.name]
    saved = torch.load(path,map_location="cuda",weights_only=True)
    obj,point = normalize(obj,point,lab,saved["stats"])
    o,x = masked(obj[:,:20],point,variant)
    o = torch.cat([o,obj[:,20:]],1)
    net = Region().cuda().eval()
    results = []
    for state in saved["states"]:
        net.load_state_dict(state)
        s,q = net(o,x)
        results.append((s.sigmoid(),q.sigmoid()))
    return [torch.stack(a).mean(0) for a in zip(*results)]


if __name__=="__main__":
    train()
