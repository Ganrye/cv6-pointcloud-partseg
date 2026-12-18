"""Re-run frozen networks on the validation points and verify cached decisions."""
import sys
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from experiment import BASE, DATA, HERE, LOG, ROOT, SEEDS, Split, margin, read, scores, setup, sha
from context import context_features
from compare import load_gate, save

sys.path.insert(0, str(ROOT / "models"))
from pointnet_part_seg_b import get_model, acceptance_features


def load_networks(dual=True):
    checkpoint = LOG / "pointnet_xyz_b/checkpoints/best_model.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    model = get_model(50).cuda().eval()
    model.load_state_dict(state)
    original_state = torch.load(BASE / "mlp.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(v.cpu(), original_state[k]) for k,v in model.arb.state_dict().items())
    if not dual:
        return model, None
    sys.path.insert(0, str(LOG / "pointplus"))
    import pointplus
    path = LOG / "pointplus/ssg256/best.pt"
    assert sha(path) == read(LOG / "pointplus/backbone_lock.json")["chosen"]["sha"]
    ssg = pointplus.SSG().cuda().eval()
    # The native export contains just tensors, with no NumPy 2.x training metadata.
    native = LOG / "pointplus/native_backbone/checkpoints/best_model.pth"
    weights = torch.load(native, map_location="cpu", weights_only=True)["model_state_dict"]
    assert int(weights["resolution"]) == 256
    ssg.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith("net.")})
    return model, ssg


def support(ssg, xyz, category, legal, i, pos, a, b):
    from pointplus import geometry, predict
    logits, _ = predict(ssg, xyz, category, geometry(xyz, "ssg256"), legal)
    prob = torch.zeros_like(logits)
    for j, mask in enumerate(legal[category]):
        ids = mask.nonzero().flatten()
        v = logits[j, :, ids]
        prob[j, :, ids] = (v - v.logsumexp(-1, keepdim=True)).exp()
    conf, first = prob.max(-1)
    idx = conf.argsort(dim=-1, stable=True)[:, :409]
    valid = torch.zeros_like(first, dtype=torch.bool).scatter_(1, idx, True)[i, pos]
    hard = first[i, pos]
    pa = torch.where(valid, prob[i, pos, a], (hard == a).float())
    pb = torch.where(valid, prob[i, pos, b], (hard == b).float())
    return torch.stack([valid, pa, pb, pb - pa, hard == a, hard == b], dim=-1)


@torch.no_grad()
def predict(model, ssg, gate, kind, cut, xyz, category):
    """Accepts normalized XYZ [B,2048,3] and known object classes [B]. No GT."""
    fields = model.frozen(xyz.transpose(1, 2), F.one_hot(category, 16).float())
    _, first, candidates, _, q, *_ = fields
    proposals = q.argmax(-1)
    i, j = (first.gather(1, candidates) != proposals).nonzero(as_tuple=True)
    if not i.numel():
        return first.clone()
    pos = candidates[i, j]
    a, b = first[i, pos], proposals[i, j]
    features = [acceptance_features(*fields)[i, j]]
    if kind.endswith("labels"):
        features.extend((F.one_hot(a, 50), F.one_hot(b, 50)))
    if "context" in kind:
        features.append(context_features(xyz, first, candidates, proposals, i, pos, a, b))
    if "ssg" in kind:
        features.append(support(ssg, xyz, category, model.frozen.mask, i, pos, a, b))
    score = margin(gate(torch.cat(features, 1)))
    result = first.clone()
    result[i, pos] = torch.where(score > cut, b, a)
    return result


@torch.no_grad()
def main(limit, only):
    setup()
    model, ssg = load_networks(dual=only != "single")
    val = Split("val")
    n = min(limit, val.n) if limit else val.n
    xyz = torch.as_tensor(np.load(DATA / "val/x.npy")[:n], device="cuda")
    category = torch.as_tensor(val.cat[:n], device="cuda", dtype=torch.long)
    summary = {}
    print("torch", torch.__version__, flush=True)
    for track, choice in read(HERE / "lock.json")["choices"].items():
        if only != "both" and only != track:
            continue
        kind, cut = choice["kind"], choice["cut"]
        features = val.inputs(kind)
        gate = load_gate(kind, SEEDS[0], features.size(1))
        expected = val.first.copy()
        score = scores(gate, features)[0]
        accepted = score > cut
        expected[val.objects[accepted], val.point[accepted]] = val.b[accepted]
        batches = []
        batch = 24 if track == "dual" else 8
        for k in range(0, n, batch):
            sl = slice(k, k + batch)
            batches.append(predict(model, ssg, gate, kind, cut, xyz[sl], category[sl]))
        actual = torch.cat(batches).cpu().numpy()
        mismatches = int((expected[:n] != actual).sum())
        summary[track] = dict(n=n, points=n*2048, batch=batch, mismatches=mismatches, seed=SEEDS[0],
                              parameters=sum(p.numel() for p in gate.parameters()))
        print(track, summary[track], flush=True)
    if n == val.n:
        save("inference_check_" + only + ".json", dict(torch=torch.__version__, results=summary))
    assert all(r["mismatches"] == 0 for r in summary.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--track", choices=["both", "single", "dual"], default="single")
    args = parser.parse_args()
    main(args.limit, args.track)
