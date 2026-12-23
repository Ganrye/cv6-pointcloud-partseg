"""189-D disagreement features and 78-D per-point expert weights."""

import torch
from torch import nn
import torch.nn.functional as F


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
        distance = distance.masked_fill(~valid, 0.0)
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
                w = m / m.sum(1, keepdim=True).clamp_min(1.0)
                v = norm[:, :k]
                mu = (w[..., None] * v).sum(1)
                dv = v - mu[:, None]
                cov = dv.transpose(1, 2) @ (dv * w[..., None])
                cols.extend(
                    [
                        mu.norm(dim=1),
                        *mu.unbind(1),
                        cov.square().sum((1, 2)),
                        cov.diagonal(dim1=1, dim2=2).sum(1),
                    ]
                )
        chunks.append(torch.stack(cols, 1))
    return torch.cat(chunks)


def network(experts=4):
    width = {3: 65, 4: 78}[experts]
    return nn.Sequential(nn.Linear(width, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, experts))


def local_probabilities(fields, legal):
    """Pack category-specific labels. Unavailable B positions contain zero mass."""
    raw, _, idx, _, patch, *_ = fields

    def local(probs):
        index = legal[:, None].clamp_min(0).expand(-1, probs.size(1), -1)
        return probs.gather(-1, index).masked_fill(legal[:, None] < 0, 0)

    p = local(raw)
    b = torch.zeros_like(p).scatter_(1, idx[..., None].expand(-1, -1, 6), local(patch))
    return p, b


def features(xyz, cat, p, b, q, v, a):
    kn = torch.cdist(xyz, xyz).topk(16, largest=False).indices
    row = torch.arange(len(p), device=p.device)[:, None, None]
    rel = xyz[row, kn] - xyz[:, :, None]
    geom = torch.cat([rel.abs().mean(2), rel.mean(2), rel.norm(dim=-1).amax(-1, True)], -1)

    def summary(r):
        top = r.topk(2, -1).values
        return [r, top, top[:, :, :1] - top[:, :, 1:], -(r * r.clamp_min(1e-8).log()).sum(-1, True)]

    def feat(r, other):
        major = r.argmax(-1, keepdim=True)
        z = summary(r)
        return torch.cat(z[:3] + [other.gather(-1, major), z[3], r[row, kn].mean(2).gather(-1, major)], -1)

    x = torch.cat(
        [
            feat(p, q),
            feat(q, p),
            v / 6,
            xyz,
            geom * 10,
            (p - q).abs().sum(-1, True),
            F.one_hot(cat, 16).float()[:, None, :].expand(-1, 2048, -1),
        ],
        -1,
    )
    active = b.sum(-1, True) > 0.5

    def diff(left, right):
        return (left - right).abs().sum(-1, True)

    x = torch.cat([x, *summary(b), active * diff(b, p), active * diff(b, q), active], -1)
    m = torch.cat([torch.ones_like(active), active, v > 0], -1)
    P = torch.stack([p, b, q], -2)
    if a is None:
        return x, P, m
    x = torch.cat([x, *summary(a), (a.unsqueeze(-2) - P).abs().sum(-1) * m], -1)
    valid = torch.cat([m, torch.ones_like(active)], -1)
    assert x.shape[-1] == 78 and x.isfinite().all()
    return x, torch.cat([P, a[:, :, None, :]], -2), valid


def mix(x, P, m, models):
    w = torch.stack([net(x).masked_fill(~m, -1e5).softmax(-1) for net in models]).mean(0)
    assert not w[~m].any()
    prob = (w[..., None] * P).sum(-2)
    assert torch.allclose(prob.sum(-1), torch.ones_like(w[..., 0]), atol=1e-5)
    return prob, w
