"""Check XYZ expert provenance and cache the PointNet-only control without changing old files."""
from pathlib import Path
import sys,csv
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"xyz_main_fusion_20261218"
OUT=ROOT/"cache"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(OLD))
from xyz_gate import (GEO,BANK,RET,CACHE,W,ids,sha,dump,read,setup,data,gpu,
                      batches,SEEDS,network,mix,DATA)
from fusion import locked
from verify_gain import part_scores,truth
from assess_gain import context,metrics,compare,counts


def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def unchanged():
    best=locked()["best"]
    assert best["alpha"]==.5 and best["penalty"]==5.
    verified=read(OLD/"verified.json")
    assert verified["selection"]==sha(OLD/"selection.json")
    geo=read(GEO/"verified.json")
    assert all(sha(BANK/k)==v for k,v in geo["new"].items())
    return dict(verified=sha(OLD/"verified.json"),gate=sha(OLD/"gate.json"),
                pointnet=verified["previous"]["best_model.pth"],geometry=geo["new"],
                sources=sha(ROOT/"sources.py"))


@torch.no_grad()
def replay(stage):
    base=unchanged()
    split,ix=ids(stage)
    assert data(split,"x").shape[1:]==(2048,3)
    with np.load(CACHE/f"{stage}_mix.npz") as z:
        frozen=z["four"]
    nets=[]
    for seed in SEEDS:
        net=network()
        net.load_state_dict(torch.load(W/f"four_{seed}.pt",map_location="cpu",weights_only=True))
        nets.append(net.eval())
    prob=np.empty_like(frozen)
    rule=np.empty_like(frozen)
    maxerr=0.
    for j,(x,P,m) in batches(stage):
        # batches() asserts 3-channel PointNet and exact candidate indices.
        p,b=P[:,:,0],P[:,:,1]
        assert (m[:,:,1].sum(1)==409).all()
        sl=slice(j,j+len(x))
        prob[sl]=p.cpu().numpy()
        rule[sl]=torch.where((b.amax(-1,True)>=p.amax(-1,True)),b,p).cpu().numpy()
        if stage!="tune":
            check,w=mix(x,P,m,nets)
            maxerr=max(maxerr,float(np.max(np.abs(check.cpu().numpy()-frozen[sl]))))
    assert maxerr<1e-6
    # Tune predictions are the original 3-fold out-of-fold gate outputs.
    assert len(prob)==len(ix) and np.isfinite(prob).all()
    path=OUT/f"{stage}_first.npz"
    np.savez(path,point=prob,rule=rule)
    result=dict(previous=base,stage=stage,n=len(ix),channels=3,gate="oof" if stage=="tune" else "replayed",
             max_error=maxerr,cache=sha(path),four=sha(CACHE/f"{stage}_mix.npz"),
             visual=sha(CACHE/f"{split}_visual.npz"),retrieval=sha(RET/f"{split}.npz"))
    dump(OUT/f"{stage}.json",result)
    print(stage,"verified",len(ix),maxerr,flush=True)


if __name__=="__main__":
    setup()
    for stage in ("tune","review","test"):
        replay(stage)
