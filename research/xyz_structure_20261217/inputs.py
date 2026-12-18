"""XYZ only. Export train probabilities with the frozen 189-D gate."""
from pathlib import Path
import sys
import json
import csv
import time

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent/"xyz_soft_presence_20261217"
sys.path.insert(0,str(SOFT))
from common import identity, setup, BASE, read, sha, load
from build import OLD, DATA, data, gpu, load_networks
from compare import load_gate
from verify import context_features, acceptance_features, margin
import torch
import torch.nn.functional as F
import numpy as np

CACHE = HERE/"cache"
CACHE.mkdir(exist_ok=True)


def check():
    hashes = identity()
    assert hashes==read(SOFT/"comparison.json")["hashes"]
    return hashes


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def write(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def predict(model,gate,xyz,c,parts):
    fields = model.frozen(xyz.transpose(1,2),F.one_hot(c,16).float())
    p,first,idx,_,q,*_ = fields
    lab = q.argmax(-1)
    i,j = (first.gather(1,idx)!=lab).nonzero(as_tuple=True)
    if len(i):
        point = idx[i,j]
        a,b = first[i,point],lab[i,j]
        features = torch.cat([acceptance_features(*fields)[i,j],F.one_hot(a,50),F.one_hot(b,50),
                              context_features(xyz,first,idx,lab,i,point,a,b)],1)
        take = margin(gate(features))>.05
        p[i[take],point[take]] = q[i[take],j[take]]
    mask = parts[c]
    result = p.gather(2,mask[:,None].clamp_min(0).expand(-1,2048,-1))
    return result.masked_fill(mask[:,None]<0,0)


@torch.no_grad()
def main():
    setup()
    initial = check()
    meta = read(DATA/"train/objects.json")
    parts = gpu(np.array([p+[-1]*(6-len(p)) for p in meta["parts"]])).long()
    model,_ = load_networks(False)
    gate = load_gate("context_labels",493,189)
    with np.load(OLD/"cache/val.npz") as z:
        ref = z["base"][:8]
    probe = predict(model,gate,gpu(data("val","x")[:8]),gpu(data("val","c")[:8]).long(),parts)
    assert np.allclose(ref,probe.cpu().numpy(),atol=1e-6)
    x,c = data("train","x"),data("train","c")
    assert len(x)==12105
    path = CACHE/"train_prob.npy"
    if path.exists():
        raise FileExistsError(path)
    dest = np.lib.format.open_memmap(path,mode="w+",shape=(len(x),2048,6),dtype="float32")
    t = time.perf_counter()
    for j in range(0,len(x),24):
        sl = slice(j,j+24)
        p = predict(model,gate,gpu(x[sl]),gpu(c[sl]).long(),parts)
        assert torch.allclose(p.sum(2),torch.ones_like(p[...,0]),atol=1e-5)
        dest[sl] = p.cpu().numpy()
        if j%1200==0:
            print(j,round(time.perf_counter()-t,1),flush=True)
    dest.flush()
    assert initial==check()
    dump(CACHE/"inputs.json",dict(hashes=initial,train=len(x),probe=len(ref)))


if __name__=="__main__":
    main()
