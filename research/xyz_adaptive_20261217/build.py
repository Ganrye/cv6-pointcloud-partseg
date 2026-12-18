"""Build XYZ-only scores for a 20-object pool. No val/test labels are read."""
import json
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"xyz_retrieval_20261217"
sys.path.insert(0,str(OLD))
from prepare import (BASE, DATA, LOG, OUT, PREV, data, describe, embed, gpu,
                     load_networks, read, setup, sha)
import torch
import torch.nn.functional as F
import numpy as np

CACHE = HERE/"cache"
POOL = 20


def audit():
    weights = [LOG/"pointnet_xyz_b/checkpoints/best_model.pth", BASE/"mlp.pt",
               OUT/"context_labels_493.pt", *sorted((OLD/"cache").glob("blend_*.pt"))]
    hashes = {p.name:sha(p) for p in weights}
    recorded = read(OLD/"lock.json")["hashes"]
    for w in weights[:3]:
        assert hashes[w.name]==recorded[w.name]
    protocol = read(BASE/"protocol.json")
    assert sha(BASE/"protocol.json")==read(PREV/"lock.json")["protocol"]
    seen = set()
    for split,n in zip(("train","val","test"),(12105,1867,2874)):
        m = read(DATA/split/"objects.json")
        ids = [r[0] for r in m["objects"]]
        assert len(ids)==len(set(ids))==n and not seen.intersection(ids)
        seen.update(ids)
        assert m["split"]["membership_sha256"]==protocol["split"]["membership_sha256"]
        assert m["categories"]==read(OLD/"lock.json")["classes"]
        if split=="val":
            for s in ("tune","review"):
                assert [ids[i] for i in protocol[s]]==protocol[s+"_ids"]
            assert sorted(protocol["tune"]+protocol["review"])==list(range(n))
    return hashes


def encode(net,x,c,parts):
    logits,_,features = net.forward_with_features(x.transpose(1,2).contiguous(),F.one_hot(c,16).float())
    allowed = parts[c]
    prob = logits.gather(2,allowed[:,None].clamp_min(0).expand(-1,2048,-1))
    prob = prob.masked_fill(allowed[:,None]<0,-torch.inf).softmax(2)
    top = prob.topk(64,dim=1).values
    count = F.one_hot(prob.argmax(-1),6).sum(1).float()
    mass = prob.sum(1)
    centroid = (prob.transpose(1,2)@x)/mass.clamp_min(1e-6)[...,None]
    spread = (prob.transpose(1,2)@x.square())/mass.clamp_min(1e-6)[...,None]-centroid.square()
    cols = [mass.log1p(),count.log1p(),top[:,0],top[:,3],top[:,15],top[:,63],
            (prob.square().sum(1)/mass.clamp_min(1e-6)),
            *[(prob>v).sum(1).float().log1p() for v in (.05,.25,.75)],
            *spread.unbind(-1)]
    f = features.transpose(1,2).half()
    return f,describe(x,f.float()),torch.stack(cols,dim=2)


def nearest(q, desc, c, tc, start=None):
    sim = q@desc.T
    sim.masked_fill_(c[:,None]!=tc[None],-torch.inf)
    if start is not None:
        i = torch.arange(len(q),device=q.device)
        sim[i,i+start] = -torch.inf
    values,ids = sim.topk(POOL)
    assert torch.isfinite(values).all()
    return ids,values/2.99


def train(net,parts,mem):
    x,c,y = [data("train",k) for k in ("x","c","y")]
    tc = gpu(c).long()
    desc,stats = [],[]
    for j in range(0,len(x),32):
        sl = slice(j,j+32)
        f,d,s = encode(net,gpu(x[sl]),tc[sl],parts)
        mem[sl] = f.cpu().numpy()
        desc.append(d)
        stats.append(s)
        if j%3200==0:
            print("bank",j,flush=True)
    mem.flush()
    desc = torch.cat(desc)
    labels = gpu(y).long()-parts[tc,:1]
    counts = torch.zeros(len(y),6,device="cuda").scatter_add_(1,labels,torch.ones_like(labels,dtype=torch.float))
    assert (counts[parts[tc]<0]==0).all()
    chunks = [nearest(desc[j:j+256],desc,tc[j:j+256],tc,j) for j in range(0,len(x),256)]
    ids,sim = [torch.cat(a) for a in zip(*chunks)]
    assert not (ids==torch.arange(len(x),device="cuda")[:,None]).any()
    np.savez(CACHE/"train.npz",stats=torch.cat(stats).cpu().numpy(),counts=counts.cpu().numpy(),
             ids=ids.cpu().numpy(),sim=sim.cpu().numpy())
    return desc,tc


def query(net,parts,mem,desc,tc,split):
    x,c = [data(split,k) for k in ("x","c")]
    tx,ty = [data("train",k) for k in ("x","y")]
    with np.load(OLD/"cache"/(split+".npz")) as z:
        reference = z["near_ids"]
        previous = z["vote"]
    rows = []
    for j in range(0,len(x),8):
        sl = slice(j,j+8)
        pts,cat = gpu(x[sl]),gpu(c[sl]).long()
        f,d,stats = encode(net,pts,cat,parts)
        ids,sim = nearest(d,desc,cat,tc)
        idx = ids.cpu().numpy()
        # Resolve ties in the same order as the original top five.
        if not np.array_equal(reference[sl],idx[:,:5]):
            for r,(a,b) in enumerate(zip(reference[sl],idx)):
                if not np.array_equal(a,b[:5]):
                    assert set(a)<=set(b)
                    idx[r] = np.r_[a,b[~np.isin(b,a)]]
            sim = (d[:,None,:]*desc[gpu(idx)]).sum(-1)/2.99
        q = embed(pts,f,True)
        scores,labels = [],[]
        for start in range(0,POOL,5):
            ref = idx[:,start:start+5]
            keys = embed(gpu(tx[ref]),gpu(mem[ref]),False)
            score,match = (q[:,None]@keys.transpose(-1,-2)).max(-1)
            lab = gpu(ty[ref]).long()-parts[cat,0,None,None]
            labels.append(lab.gather(2,match).byte())
            scores.append(score)
        scores,labels = torch.cat(scores,1),torch.cat(labels,1)
        v = pts.new_zeros(len(pts),2048,6)
        v.scatter_add_(2,labels[:,:5].long().transpose(1,2),(scores[:,:5].float()*12).softmax(1).transpose(1,2))
        assert np.allclose(v.cpu().numpy(),previous[sl],atol=1e-6)
        rows.append([idx,sim.cpu().numpy(),stats.cpu().numpy(),scores.cpu().numpy(),labels.cpu().numpy()])
        if j%600==0:
            print(split,j,flush=True)
    np.savez(CACHE/(split+".npz"),**dict(zip(("ids","sim","stats","scores","labels"),
                                             [np.concatenate(a) for a in zip(*rows)])))


@torch.no_grad()
def main():
    setup()
    CACHE.mkdir(exist_ok=True)
    initial = audit()
    model,_ = load_networks(False)
    net = model.frozen.net
    parts = gpu(np.array([p+[-1]*(6-len(p)) for p in read(DATA/"train/objects.json")["parts"]])).long()
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        mem = np.memmap(Path(folder)/"features.dat",mode="w+",dtype="float16",shape=(12105,2048,128))
        try:
            desc,tc = train(net,parts,mem)
            for split in ("val","test"):
                query(net,parts,mem,desc,tc,split)
                print(split,round(time.perf_counter()-t,1),flush=True)
        finally:
            mem._mmap.close()
    assert initial==audit()
    (CACHE/"complete.json").write_text(json.dumps(initial,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
