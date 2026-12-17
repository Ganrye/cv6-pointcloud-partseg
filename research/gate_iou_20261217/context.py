"""Geometry and consensus at multiple radii, using predicted labels only."""
import hashlib
from pathlib import Path
import numpy as np
import torch


@torch.no_grad()
def context_features(xyz, first, candidates, proposals, objects, point, a, b, batch=2048):
    # Combine the 409 proposals with unchanged noncandidates.
    field = first.scatter(1, candidates.long(), proposals)
    chunks = []
    for sl in torch.arange(len(point), device=xyz.device).split(batch):
        i = objects[sl].long()
        center = xyz[i, point[sl].long()]
        offsets = xyz[i] - center[:, None]
        d2 = offsets.square().sum(-1)
        # Exclude duplicate locations introduced by replacement sampling.
        d2.masked_fill_(d2 <= 1e-12, float("inf"))
        index = d2.argsort(dim=1, stable=True)[:, :96]
        distance = d2.gather(1, index).sqrt()
        valid = distance.isfinite()
        distance = distance.masked_fill(~valid, 0.)
        pre = first[i[:, None], index]
        post = field[i[:, None], index]
        rel = offsets.gather(1, index[:, :, None].expand(-1, -1, 3))
        radius = distance.amax(1).clamp_min(1e-6)
        norm = rel / radius[:, None, None]
        cols = [radius]
        for label in (a[sl, None], b[sl, None]):
            anchor = (pre == label) & (post == label) & valid
            for mask in ((pre == label) & valid, (post == label) & valid, anchor):
                d = distance.masked_fill(~mask, float("inf")).amin(1)
                cols.append((d / radius).clamp_max(1.25))
                for k in (8, 32, 96):
                    cols.append(mask[:, :k].float().mean(1))
            for k in (32, 96):
                m = anchor[:, :k].float()
                w = m / m.sum(1, keepdim=True).clamp_min(1.)
                v = norm[:, :k]
                mu = (w[..., None] * v).sum(1)
                dv = v - mu[:, None]
                cov = dv.transpose(1, 2) @ (dv * w[..., None])
                cols.extend([mu.norm(dim=1), *mu.unbind(1), cov.square().sum((1, 2)),
                             cov.diagonal(dim1=1, dim2=2).sum(1)])
        chunks.append(torch.stack(cols, 1))
    return torch.cat(chunks)


def cached_context(split, out, data):
    path = out / (split.split + "_context.npy")
    xyz = np.load(data / split.split / "x.npy")
    inputs = [xyz, split.first, split.idx, split.lab, split.objects, split.point, split.a, split.b]
    key = hashlib.sha256(Path(__file__).read_bytes())
    for arr in inputs:
        key.update(np.ascontiguousarray(arr))
    stamp = path.with_suffix(".sha256")
    if not (path.exists() and stamp.exists() and stamp.read_text() == key.hexdigest()):
        feats = context_features(*(torch.as_tensor(v, device="cuda") for v in inputs))
        assert torch.isfinite(feats).all()
        np.save(path, feats.cpu().numpy())
        stamp.write_text(key.hexdigest())
    return torch.from_numpy(np.load(path))
