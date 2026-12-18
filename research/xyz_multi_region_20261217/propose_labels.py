"""XYZ regional reclassification with two-fold training predictions."""
from pathlib import Path
import sys,csv
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"xyz_region_gain_20261217"
sys.path.insert(0,str(OLD))
from gain_data import BASE,DATA,INPUT,BANK,read,sha,dump,fingerprint,data,setup,gpu,TRACKS
from gain_net import dataset
from train_geo import array,predict as patch_predict
from common import load
from presence import infer

CACHE = HERE/"cache"
WEIGHTS = HERE/"weights"
for folder in (CACHE,WEIGHTS):
    folder.mkdir(exist_ok=True)
FOLDS = (713,714)
MODEL = HERE/"proposal.json"


def write(file,rows):
    with (HERE/file).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit():
    state = read(OLD/"verified.json")
    assert state["unchanged"]==fingerprint() and sha(OLD/"selection.json")==state["selection"]
    assert all(sha(OLD/"weights"/key)==v for key,v in state["new"].items())
    return sha(OLD/"verified.json")


def info(stage):
    assert stage in ("train","tune","review","test")
    split = "val" if stage in ("tune","review") else stage
    ids = np.asarray(read(BASE/"protocol.json")[stage]) if split=="val" else np.arange(len(data(split,"c")))
    meta = read(DATA/split/"objects.json")
    c = data(split,"c")[ids].astype(np.int64)
    off = np.array([p[0] for p in meta["parts"]])[c]
    k = np.array([len(p) for p in meta["parts"]])[c]
    return split,ids,c,off,k


def layout(split,ids):
    idx = array(split,"geometry_idx")[ids].reshape(len(ids),256).astype(np.int64)
    packed = array(split,"packed")[ids]
    inv = array(split,"inverse")[ids]
    rep = np.take_along_axis(packed,idx,1)
    lookup = np.full(inv.shape,256,dtype=np.int16)
    np.put_along_axis(lookup,idx,np.arange(256,dtype=np.int16)[None],1)
    slots = np.take_along_axis(lookup,inv,1)
    assert np.all(np.take_along_axis(slots,rep,1)==np.arange(256))
    return rep,slots


def inputs(stage):
    split,ids,c,off,k = info(stage)
    rep,slots = layout(split,ids)
    if stage=="train":
        assert sha(INPUT)==read(OLD/"cache/input.json")["sha"]
        prob = np.load(INPUT,mmap_mode="r")
        p = np.take_along_axis(prob,rep[...,None],1)
        exists = infer("train").cpu().numpy()
    else:
        ev,prob,_,_ = load(stage)
        p = prob.gather(1,gpu(rep).long()[...,None].expand(-1,-1,6)).cpu().numpy()
        exists = ev.exists.cpu().numpy()
        del ev,prob
    q = np.concatenate([patch_predict(split,ids[j:j+512],"geometry").cpu().numpy()
                        for j in range(0,len(ids),512)])
    p = p.reshape(-1,32,8,6)
    assert np.allclose(p.sum(-1),1.,atol=2e-5)
    geom = array(split,"geometry_feat")[ids]
    return (geom,p,q,exists,c,k),rep,slots,off


class Proposal(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu",torch.zeros(64))
        self.register_buffer("sd",torch.ones(64))
        self.point = nn.Sequential(nn.Linear(64+6*5+16,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.region = nn.Sequential(nn.Linear(96,48),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Dropout(.10),nn.Linear(48,6))

    def forward(self,geom,p,q,exist,c,k):
        g = ((geom.float()-self.mu)/self.sd).clamp(-6,6)
        context = torch.cat([exist,F.one_hot(c,16).float()],1)[:,None,None].expand(-1,32,8,-1)
        lp,lq = p.clamp_min(.0001).log(),q.clamp_min(.0001).log()
        h = self.point(torch.cat([g,p,q,lp*.25,lq*.25,context],-1))
        u = self.region(torch.cat([h.mean(2),h.amax(2)],-1))
        residual = self.head(torch.cat([h,u[:,:,None].expand_as(h)],-1))
        logits = .6*lp+.4*lq+residual
        return logits.masked_fill(torch.arange(6,device=k.device)>=k[:,None,None,None],-1e4)


@torch.no_grad()
def predict(model,x,idx):
    model.eval()
    return torch.cat([model(*(v[s] for v in x)).softmax(-1) for s in idx.split(128)])


def run(stage):
    setup()
    state = audit()
    paths = [WEIGHTS/f"proposal_{s}.pt" for s in FOLDS]
    if stage=="train" and (MODEL.exists() or any(p.exists() for p in paths)):
        raise FileExistsError("Use an empty sibling folder for new weights")
    if stage!="train":
        assert read(MODEL)["prior"]==state
    raw,rep,slots,off = inputs(stage)
    x = tuple(gpu(a) for a in raw)
    geom,p,q,exist,c,k = x
    out = torch.zeros_like(p)
    ids = torch.arange(len(p),device="cuda")
    if stage=="train":
        y = (np.take_along_axis(data("train","y"),rep,1)-off[:,None]).reshape(-1,32,8)
        y = gpu(y).long()
        assert ((y>=0)&(y<k[:,None,None])).all()
        fold = np.empty(len(p),dtype=np.int8)
        rng = np.random.default_rng(2026)
        for cat in range(16):
            group = rng.permutation(np.flatnonzero(raw[4]==cat))
            fold[group] = np.arange(len(group))%2
        np.save(CACHE/"fold.npy",fold)
        fold = gpu(fold)
    records = []
    for i,(seed,path) in enumerate(zip(FOLDS,paths)):
        torch.manual_seed(seed)
        net = Proposal().cuda()
        if stage=="train":
            train,held = ids[fold!=i],ids[fold==i]
            sd,mu = torch.std_mean(geom[train[::4]].float(),(0,1,2))
            net.mu.copy_(mu)
            net.sd.copy_(sd.clamp_min(.001))
            opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.0001)
            for epoch in range(14):
                total = 0.
                for s in train[torch.randperm(len(train),device="cuda")].split(96):
                    logits = net(*(v[s] for v in x))
                    loss = F.cross_entropy(logits.reshape(-1,6),y[s].reshape(-1))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += loss.detach()*len(s)
                sched.step()
                assert torch.isfinite(total)
                records.append(dict(seed=seed,held_fold=i,epoch=epoch+1,loss=float(total)/len(train)))
            with path.open("xb") as f:
                torch.save(net.cpu().state_dict(),f)
            out[held] = predict(net.cuda(),x,held)
            print("OOF",seed,len(train),len(held),flush=True)
        else:
            assert sha(path)==read(MODEL)["weights"][path.name]
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            out += predict(net,x,ids)/len(paths)
    assert (out.sum(-1)-1).abs().max()<1.e-5
    assert (out.argmax(-1)<k[:,None,None]).all()
    if stage=="train":
        write("proposal_loss.csv",records)
        dump(MODEL,dict(prior=state,weights={path.name:sha(path) for path in paths},
                        split=sha(CACHE/"fold.npy"),epochs=14))
    dest = CACHE/f"{stage}_proposal.npz"
    np.savez(dest,slots=slots,rep=rep,p=raw[1],q=raw[2],exist=raw[3],out=out.cpu().numpy())
    assert state==audit()
    dump(CACHE/(stage+"_proposal.json"),dict(sha=sha(dest),model=sha(MODEL)))
    print(stage,"proposals ready",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
