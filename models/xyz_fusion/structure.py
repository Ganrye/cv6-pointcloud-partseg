"""Connected-component features and continuous small-part correction."""

import torch
from torch import nn
import torch.nn.functional as F

K = 64


def unique_indices(src):
    # Stable: the first sample represents every copy of its original point.
    s, order = src.sort(dim=1, stable=True)
    # scatter_reduce is avoided for reproducibility on CUDA.
    flag = torch.ones_like(s, dtype=torch.bool)
    flag[:, 1:] = s[:, 1:] != s[:, :-1]
    rank = flag.long().cumsum(1) - 1
    inverse = rank.gather(1, order.argsort(1))
    first = torch.where(flag, order, src.size(1))
    # Pack unique indices in source-index order.
    key = (~flag).long() * src.size(1) + torch.arange(src.size(1), device=src.device)
    packed = first.gather(1, key.argsort(1))
    return packed, inverse


def connected(adjacency):
    # At most 63 edges in a shortest path for 64 nodes.
    reach = adjacency.float()
    for _ in range((reach.shape[-1] - 1).bit_length()):
        reach = (reach @ reach > 0).float()
    return reach


def extract(x, p, src):
    device = x.device
    count, n, _ = x.shape
    packed, inverse = unique_indices(src)
    valid = packed < n
    if int(valid.sum(1).min()) < K:
        raise ValueError("Need 64 distinct source points.")
    batch = torch.arange(count, device=device)[:, None]
    rep = packed.clamp_max(n - 1)
    ux = x[batch, rep]
    up = p[batch, rep] * valid[..., None]
    winners = p.argmax(-1)
    hard = torch.zeros(count, 6, device=device).scatter_add_(1, winners, torch.ones_like(p[..., 0]))
    mass = p.sum(1)
    val, idx = up.transpose(1, 2).topk(K, dim=-1)
    ids = batch[:, :, None]
    pos = ux[ids, idx]
    local = up[ids, idx]
    part = torch.arange(6, device=device)[None, :, None, None]
    other = local.masked_fill(part == torch.arange(6, device=device), 0).amax(3)
    # Nearest distinct physical samples, not entries of the resampled array.
    dist = torch.cdist(pos.reshape(count, -1, 3), ux).view(count, 6, K, n)
    dist.masked_fill_(~valid[:, None, None, :], torch.inf)
    dist.scatter_(3, idx[..., None], torch.inf)
    d, nn = dist.topk(16, largest=False)
    del dist
    support = up[ids[..., None], nn, part]
    # A part's strongest 64 distinct points are connected at local 8-NN scale.
    active = val >= torch.maximum(0.3 * val[..., :1], val.new_tensor(0.025))
    pair = torch.cdist(pos, pos)
    radius = d[..., 7]
    edges = pair <= torch.minimum(radius[..., None], radius[..., None, :]) + 1e-6
    edges &= active[..., None] & active[..., None, :]
    edges.diagonal(dim1=-2, dim2=-1).copy_(active)
    reach = connected(edges)
    size = reach.sum(3)
    mean_score = (reach @ val[..., None]).squeeze(-1) / size.clamp_min(1)
    degree = (edges.sum(3) - active.long()).float()
    # PCA of the largest supported connected component per part.
    largest = size.argmax(2)
    mask = reach.gather(2, largest[:, :, None, None].expand(-1, -1, 1, K)).squeeze(2)
    weights = mask / mask.sum(-1, True).clamp_min(1)
    center = (weights[..., None] * pos).sum(2)
    rel = pos - center[:, :, None]
    cov = (rel * weights[..., None]).transpose(-2, -1) @ rel
    eig = torch.linalg.eigvalsh(cov.cpu()).to(device).clamp_min(0)
    ratio = eig / eig[..., 2:].clamp_min(1e-8)
    a = active.sum(2).float()
    biggest = size.amax(2)
    point = torch.stack(
        [
            val,
            other,
            val - other,
            support[..., :4].mean(-1),
            support.mean(-1),
            support.amax(-1),
            (support > 0.2).float().mean(-1),
            radius,
            d[..., 15],
            size.log1p(),
            degree,
            mean_score,
            mask,
            rel.norm(dim=-1),
            *pos.unbind(-1),
        ],
        -1,
    )
    obj = torch.stack(
        [
            hard.log1p(),
            mass.log1p(),
            val[..., 0],
            val[..., 3],
            val[..., 15],
            val[..., 31],
            val[..., 63],
            val.mean(-1),
            a.log1p(),
            biggest.log1p(),
            biggest / a.clamp_min(1),
            degree.mean(-1),
            (size == 1).float().mean(-1),
            eig.sum(2).sqrt(),
            1 - ratio[..., 1],
            ratio[..., 1] - ratio[..., 0],
            ratio[..., 0],
            *center.unbind(-1),
        ],
        -1,
    )
    original = rep[ids, idx]
    return dict(obj=obj, point=point, original=original.short(), index=idx.short(), inverse=inverse.short())


class Region(nn.Module):
    def __init__(self):
        super().__init__()
        self.part = nn.Sequential(nn.Linear(70, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
        self.local = nn.Sequential(nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.presence = nn.Sequential(nn.Linear(72, 24), nn.SiLU(), nn.Linear(24, 1))
        self.score = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, obj, point):
        u, v = self.part(obj), self.local(point)
        s = self.presence(torch.cat((u, v.mean(1), v.amax(1)), 1))
        q = self.score(torch.cat([u[:, None].expand(-1, v.size(1), -1), v], 2))
        return s[:, 0], q[:, :, 0]


def normalize(obj, point, lab, stats):
    a, b, c, d = stats
    o = torch.cat([((obj - a) / b).clamp(-6, 6), F.one_hot(lab, 50).float()], 1)
    return o, ((point - c) / d).clamp(-6, 6)


def correction_terms(prob, raw, q, s, objects, parts, index, inverse):
    # Map the one prediction per distinct source point back to every sampled copy.
    row = torch.zeros(len(q), prob.size(1), device=prob.device)
    logit_change = (torch.logit(q, eps=0.001) - torch.logit(raw, eps=0.001)).clamp(-3, 3)
    # When the original probability is tiny, reduce the effect of an unstable ratio.
    row.scatter_(1, index, logit_change * raw.div(0.05).clamp(max=1))
    residual = torch.zeros_like(prob)
    residual[objects, :, parts] = row.gather(1, inverse[objects])
    confidence = s
    risk = prob.new_zeros((len(prob), prob.size(2)))
    risk[objects, parts] = (1 - confidence).square()
    rescue = prob.new_zeros((len(prob), prob.size(2)))
    peak = prob.amax(1)[objects, parts]
    rescue[objects, parts] = torch.sigmoid((0.58 - peak) / 0.08) * s
    return residual, risk[:, None], rescue[:, None]


def adjust(p, terms, strength, penalty, boost):
    local, risk, rescue = terms
    score = p * torch.exp(strength * local + (boost * rescue - penalty * risk))
    return score / score.sum(2, True).clamp_min(1e-12)
