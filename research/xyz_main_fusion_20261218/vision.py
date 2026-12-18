"""Reuse main's exact depth projection, encoder and visual-head architecture on XYZ data."""
from pathlib import Path
import os,sys,json,hashlib,time
import torch
import torch.nn.functional as F
import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent/"chair_dino"
DATA = HERE.parents[1]/"log/part_seg/pointplus/cache"
CACHE = HERE/"cache"
W = HERE/"weights"
W.mkdir(exist_ok=True)
SOURCE = CACHE/"dinov2_vits14_pretrain.pth"
SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
sys.path.insert(0,str(MAIN))
# main's render16 makes a directory relative to cwd on import.
old = Path.cwd()
try:
    os.chdir(HERE)
    import render16 as r
    from heads16 import head,seeds
finally:
    os.chdir(old)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arr(split,k):
    return np.load(DATA/split/(k+".npy"),mmap_mode="r")


def init():
    assert sha(SOURCE)==SHA
    r.s={k:v.cuda().float() for k,v in torch.load(SOURCE,map_location="cpu",weights_only=True).items()}
    r.mean=torch.tensor([.485,.456,.406],device="cuda")[:,None,None]
    r.std=torch.tensor([.229,.224,.225],device="cuda")[:,None,None]
    a,b=torch.tensor(r.views,device="cuda").T[:,:,None]
    r.ca,r.sa,r.cb,r.sb=a.cos(),a.sin(),b.cos(),b.sin()
    r.off=torch.tensor(r.offset,device="cuda")


def chunks(split,ids):
    xyz=arr(split,"x")
    start=time.time()
    for j in range(0,len(ids),64):
        ix=ids[j:j+64]
        d,v=map(np.concatenate,zip(*(r.predict(torch.tensor(xyz[ix[h:h+8]],device="cuda"))
                                    for h in range(0,len(ix),8))))
        assert np.isfinite(d).all() and v.max()<=6
        if j%512==0 or j+64>=len(ids):
            print(split,j+len(ix),len(ids),round(time.time()-start,1),flush=True)
        yield ix,d,v


def fit():
    ids=np.loadtxt(MAIN/"train_ids.txt",dtype=int)
    cats=arr("train","c").reshape(-1)
    assert len(ids)==len(set(ids))==1699 and ids.min()>=0 and ids.max()<len(cats)
    assert len(np.unique(cats[ids]))==16
    parts=json.loads((DATA/"train/objects.json").read_text(encoding="utf8"))["parts"]
    labels=arr("train","y")
    X=np.empty((len(ids),2048,384),dtype=np.float16)
    pos=0
    for ix,d,_ in chunks("train",ids):
        X[pos:pos+len(ix)]=d
        pos+=len(ix)
    for i,legal in enumerate(parts):
        keep=cats[ids]==i
        x=torch.tensor(X[keep],device="cuda").float()
        target=torch.tensor(labels[ids[keep]],device="cuda").long()-legal[0]
        mu=x.mean((0,1))
        sd=x.std((0,1)).clamp_min(1e-5)
        x=(x-mu)/sd
        states=[]
        for seed in seeds:
            torch.manual_seed(seed)
            net=head(len(legal))
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.0001)
            for ep in range(20):
                for b in torch.randperm(len(x),device="cuda").split(8):
                    loss=F.cross_entropy(net(x[b]).flatten(0,1),target[b].flatten())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            assert loss.isfinite()
            states.append(net.cpu().state_dict())
        with (W/f"visual_{i}.pt").open("xb") as f:
            torch.save((mu.cpu(),sd.cpu(),states,len(legal)),f)
        print("trained",i,len(x),flush=True)


@torch.no_grad()
def infer(split):
    nets={}
    for i in range(16):
        mu,sd,states,k=torch.load(W/f"visual_{i}.pt",map_location="cpu",weights_only=True)
        models=[]
        for state in states:
            m=head(k)
            m.load_state_dict(state)
            models.append(m.eval())
        nets[i]=(mu.cuda(),sd.cuda(),models,k)
    c=arr(split,"c").reshape(-1)
    probs=np.zeros((len(c),2048,6),np.float32)
    vis=np.zeros((len(c),2048),np.uint8)
    for ix,d,v in chunks(split,np.arange(len(c))):
        vis[ix]=v
        for i in np.unique(c[ix]):
            mu,sd,models,k=nets[i]
            use=c[ix]==i
            z=(torch.tensor(d[use],device="cuda").float()-mu)/sd
            probs[ix[use],:,:k]=torch.stack([m(z).softmax(-1) for m in models]).mean(0).cpu().numpy()
    assert np.allclose(probs.sum(-1),1,atol=1e-5)
    with (CACHE/f"{split}_visual.npz").open("xb") as f:
        np.savez(f,d=probs,c=vis)


if __name__=="__main__":
    init()
    if not (HERE/"visual.json").exists():
        if any(W.glob("visual_*.pt")):
            raise FileExistsError("Partial visual weights. Use a fresh run folder.")
        fit()
        record={str(i):sha(W/f"visual_{i}.pt") for i in range(16)}
        (HERE/"visual.json").write_text(json.dumps(dict(source=SHA,weights=record,train_ids=sha(MAIN/"train_ids.txt"),
          renderer=sha(MAIN/"render16.py"),xyz={s:sha(DATA/s/"x.npy") for s in ("train","val","test")}),indent=2))
    for s in ("val","test"):
        if not (CACHE/f"{s}_visual.npz").exists():
            infer(s)
