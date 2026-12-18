"""XYZ transfer of chair_dino's five-reference vote and soft mirror rule.
Only training labels are accessed here. The feature bank is temporary.
"""
import sys
from pathlib import Path
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gate_iou_20261217"))
from experiment import BASE, DATA, LOG, OUT, read, sha, setup
from verify import load_networks, predict
from compare import load_gate
import numpy as np
import torch
import torch.nn.functional as F

CACHE = HERE / "cache"
PREV = HERE.parent / "gate_iou_20261217"
PATHS = [LOG/"pointnet_xyz_b/checkpoints/best_model.pth", BASE/"mlp.pt", OUT/"context_labels_493.pt",
         HERE.parent/"chair_dino/retrieved.pt"]


def check():
    saved = read(PREV/"paired/summary.json")["audit"]["hashes_before_and_after"]
    hashes = {p.name: sha(p) for p in PATHS}
    assert all(hashes[k] == v for k, v in saved.items())
    assert read(PREV/"lock.json")["protocol"] == sha(BASE/"protocol.json")
    seen = set()
    for split, size in zip(("train", "val", "test"), (12105, 1867, 2874)):
        meta = read(DATA/split/"objects.json")
        ids = {row[0] for row in meta["objects"]}
        assert not seen.intersection(ids) and len(ids) == len(meta["objects"]) == size
        assert meta["split"]["membership_sha256"] == read(BASE/"protocol.json")["split"]["membership_sha256"]
        seen.update(ids)
    return hashes


def data(split, name):
    return np.load(DATA/split/(name+".npy"), mmap_mode="r")


def gpu(x):
    return torch.tensor(x, device="cuda")


def describe(x, f):
    span = (x.amax(1) - x.amin(1)).clamp_min(1e-5)
    bins = ((x-x.amin(1, True))/span[:, None]*9).long().clamp(0, 8)
    code = bins[..., 0]*81 + bins[..., 1]*9 + bins[..., 2]
    grid = torch.zeros(len(x), 729, device=x.device)
    grid.scatter_add_(1, code, torch.ones_like(x[..., 0]))
    smooth = F.avg_pool3d(grid.view(-1, 1, 9, 9, 9), 3, 1, 1).flatten(1)
    blocks = [smooth.sqrt(), grid.sqrt(), f.mean(1), f.amax(1), span]
    return torch.cat([F.normalize(a)*w for a, w in zip(blocks, (1, .5, 1, .5, .7))], 1)


def embed(x, f, query):
    # Dot product is feature cosine minus half the squared aligned distance.
    low = x.amin(-2, True)
    pos = ((x-low)/(x.amax(-2, True)-low).clamp_min(.01)-.5)*1.7
    penalty = -.5*pos.square().sum(-1, True)
    terms = [penalty, torch.ones_like(penalty)]
    return F.pad(torch.cat([F.normalize(f.float(), dim=-1), pos,
                            *(terms if query else reversed(terms))], -1), (0, 3)).half()


def vote(x, f, refs, features, labels):
    q = embed(x, f, True)
    k = embed(refs, features, False)
    score, idx = (q[:, None] @ k.transpose(-1, -2)).max(-1)
    weights = (score.float()*12).softmax(1)
    result = x.new_zeros(len(x), x.shape[1], 6)
    return result.scatter_add_(2, labels.gather(2, idx).transpose(1, 2), weights.transpose(1, 2))


def mirror(x):
    distances = torch.cdist(x, x).topk(6, largest=False).values[..., -1]
    scale = distances.cpu().median(1).values.to(x.device).clamp_min(.005)
    axes = []
    for axis in (0, 2):
        coord = x[..., axis]
        center = (coord.amax(1)+coord.amin(1))*.5
        for it in range(4):
            h = coord-center[:, None]
            reflected = x.clone()
            reflected[..., axis] = 2*center[:, None]-coord
            d, idx = torch.cdist(reflected, x).min(2)
            opposite = h*h.gather(1, idx) < 0
            if it < 3:
                good = opposite & (d < scale[:, None]*1.5)
                mids = (coord+coord.gather(1, idx))*.5
                med = mids.masked_fill(~good, float("nan")).cpu().nanmedian(1).values.to(x.device)
                center = torch.where(good.sum(1)>512, med, center)
        rel = d / scale[:, None]
        score = rel.clamp_max(2).mean(1)
        valid = opposite & (h.abs()>scale[:, None]*.5) & (rel<=.8) & (score[:, None]<=.75)
        axes.append((score, idx, valid*.5*torch.exp(-2*rel.square())))
    use_z = (axes[1][0] < axes[0][0])[:, None]
    return [torch.where(use_z, axes[1][i], axes[0][i]) for i in (1, 2)]


def features(net, x, c):
    return net.forward_with_features(x.transpose(1, 2).contiguous(), F.one_hot(c,16).float())[2].transpose(1, 2).half()


def bank(net, path):
    x, c = data("train","x"), data("train","c")
    mem = np.memmap(path, mode="w+", dtype="float16", shape=(len(x),2048,128))
    desc = []
    for j in range(0,len(x),32):
        pts = gpu(x[j:j+32])
        f = features(net, pts, gpu(c[j:j+32]).long())
        mem[j:j+32] = f.cpu().numpy()
        desc.append(describe(pts, f.float()))
        if j%3200 == 0:
            print("indexed", j, flush=True)
    mem.flush()
    return mem, torch.cat(desc)


def query(split, model, gate, mem, desc, rng):
    x, c = data(split,"x"), data(split,"c")
    tx, tc, ty = [data("train", k) for k in ("x","c","y")]
    meta = read(DATA/split/"objects.json")
    offsets = np.array([parts[0] for parts in meta["parts"]],dtype=np.int64)
    pools = [np.flatnonzero(tc == k) for k in range(16)]
    rows = []
    for j in range(0,len(x),8):
        sl = slice(j,j+8)
        pts, cat = gpu(x[sl]), gpu(c[sl]).long()
        onehot = F.one_hot(cat,16).float()
        f = features(model.frozen.net, pts, cat)
        sim = describe(pts, f.float()) @ desc.T
        sim.masked_fill_(cat[:, None]!=gpu(tc)[None, :], -torch.inf)
        near = sim.topk(5).indices.cpu().numpy()
        random = np.stack([rng.choice(pools[k],5,replace=False) for k in c[sl]])
        votes = []
        for ids in (near, random):
            assert (tc[ids] == c[sl,None]).all() and (np.diff(np.sort(ids),axis=1)>0).all()
            labels = ty[ids] - offsets[c[sl],None,None]
            votes.append(vote(pts,f,gpu(tx[ids]),gpu(mem[ids]),gpu(labels)))
        # Keep the distribution of the expert selected by the frozen 189-D gate.
        pred = predict(model,None,gate,"context_labels",.05,pts,cat)
        p, first, ix, _, b, *_ = model.frozen(pts.transpose(1,2),onehot)
        change = (pred!=first).gather(1,ix)
        b = torch.where(change[...,None], b, p.gather(1,ix[...,None].expand_as(b)))
        p.scatter_(1,ix[...,None].expand_as(b),b)
        assert torch.equal(p.argmax(-1),pred)
        local = (torch.arange(6, device="cuda")+gpu(offsets[c[sl]])[:,None]).clamp_max(49)
        local = p.gather(2,local[:,None].expand(-1,2048,-1))
        legal = gpu(np.array([len(t) for t in meta["parts"]])[c[sl]])
        local.masked_fill_(torch.arange(6,device="cuda")>=legal[:,None,None],0)
        pair, alpha = mirror(pts)
        arrays = [local,*votes,pair.short(),alpha,ix.short()]
        rows.append([v.cpu().numpy() for v in arrays]+[near,random])
        if j%400 == 0:
            print(split,j,flush=True)
    result = dict(zip(("base","vote","random","pair","alpha","candidate","near_ids","random_ids"),
                      [np.concatenate(v) for v in zip(*rows)]))
    for name in ("base","vote","random"):
        assert np.allclose(result[name].sum(-1),1,atol=1e-5)
    actual = result["base"].argmax(-1)+offsets[c,None]
    if split=="test":
        assert np.array_equal(actual,np.load(OUT/"paired_predictions.npz")["new"])
    else:
        from experiment import Split, scores
        val = Split("val")
        accepted = scores(gate,val.inputs("context_labels"))[0] > .05
        expected = val.first.copy()
        expected[val.objects[accepted],val.point[accepted]] = val.b[accepted]
        assert np.array_equal(actual,expected)
    np.savez(CACHE/(split+".npz"), **result)


@torch.no_grad()
def main():
    import json
    setup()
    start = time.perf_counter()
    initial = check()
    CACHE.mkdir(exist_ok=True)
    model, _ = load_networks(False)
    gate = load_gate("context_labels",493,189)
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        mem, desc = bank(model.frozen.net, Path(tmp)/"features.dat")
        print("train",time.perf_counter()-start,flush=True)
        try:
            for split in ("val","test"):
                query(split,model,gate,mem,desc,rng)
                print(split,time.perf_counter()-start,flush=True)
        finally:
            mem._mmap.close()
            del mem
    assert check()==initial
    (CACHE/"done.json").write_text(json.dumps(initial,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
