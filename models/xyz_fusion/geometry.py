"""Independent salience-based regions and geometry-only predictions."""

import torch
from torch import nn
import torch.nn.functional as F

from .structure import unique_indices

AREAS, WIDTH = 32, 8


def moments(offset, radius):
    """Unweighted local covariance invariants and normalized centroid shift."""
    t = offset / radius.clamp_min(1e-5)[..., None, None]
    shift = t.mean(-2)
    u = t - shift[..., None, :]
    cov = u.transpose(-1, -2) @ u / u.size(-2)
    trace = cov.diagonal(dim1=-1, dim2=-2).sum(-1).clamp_min(1e-6)
    shape = cov / trace[..., None, None]
    # 1 on a line, 0 on an isotropic 3-D ball.
    linear = ((3 * shape.square().sum((-1, -2)) - 1) * 0.5).clamp(0, 1)
    center = shift.norm(dim=-1)
    return (
        linear,
        center,
        torch.cat(
            (
                shift,
                shape.flatten(-2),
                linear[..., None],
                center[..., None],
                trace[..., None],
                radius[..., None],
            ),
            -1,
        ),
    )


def propose(xyz, src):
    """Generate 32 patches of eight unique source points and a reverse map."""
    b, n, _ = xyz.shape
    device = xyz.device
    row = torch.arange(b, device=device)[:, None]
    packed, inv = unique_indices(src)
    valid = packed < n
    if int(valid.sum(1).min()) < AREAS * WIDTH + WIDTH:
        raise ValueError("Too few distinct source points")
    x = xyz[row, packed.clamp_max(n - 1)]
    d = torch.cdist(x, x)
    d.masked_fill_(~valid[:, None, :], float("inf"))
    d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    values, nn = d.topk(48, largest=False)
    lo, hi = xyz.amin(1, True), xyz.amax(1, True)
    normalized = 2 * (x - lo) / (hi - lo).clamp_min(0.01) - 1
    offset = x[row[:, :, None], nn] - x[:, :, None]
    desc = [x, normalized, normalized.abs(), x.norm(dim=-1, keepdim=True)]
    salience = torch.zeros_like(x[..., 0])
    for k in (8, 20, 48):
        radius = values[..., k - 1]
        line, boundary, block = moments(offset[:, :, :k], radius)
        desc.append(block)
        salience += (0.55 * line + 0.45 * boundary) / 3
    scale = values[..., 7].masked_fill(~valid, float("nan")).cpu().nanmedian(1).values.to(device)
    density = (values[..., 7] / scale[:, None].clamp_min(0.001)).clamp(0, 3)
    salience += 0.12 * density
    desc += [density[..., None], salience[..., None]]
    features = torch.cat(desc, -1)
    # Favor thin, protruding or relatively sparse surface patches, while
    # repelling new centers from visited locations. Never use predictions here.
    remaining = valid.clone()
    spread = x.norm(dim=-1)
    chunks = []
    for r in range(AREAS):
        score = (0.18 + salience).square() * spread
        anchor = score.masked_fill(~remaining, -1).argmax(1, keepdim=True)
        distance = d[row, anchor].squeeze(1)
        distance.scatter_(1, anchor, 0.0)
        if r == 0:
            spread = distance
        else:
            spread = torch.minimum(spread, distance)
        # Reserve the anchor even if distinct indices coincide spatially.
        remaining.scatter_(1, anchor, False)
        near = distance.masked_fill(~remaining, float("inf")).topk(WIDTH - 1, largest=False).indices
        remaining.scatter_(1, near, False)
        chunks.append(torch.cat([anchor, near], 1))
    index = torch.stack(chunks, 1)
    points = features[row[:, :, None], index]
    relative = points[..., :3] - points[:, :, :1, :3]
    points = torch.cat([points, relative, relative.norm(dim=-1, keepdim=True)], -1)
    assert torch.isfinite(points).all()
    assert (index.flatten(1).sort(1).values.diff(dim=1) > 0).all()
    return index, points, inv


class PatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(64))
        self.register_buffer("sd", torch.ones(64))
        self.points = nn.Sequential(nn.Linear(80, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.area = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.global_net = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.1))
        self.head = nn.Sequential(
            nn.Linear(208, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 6)
        )

    def forward(self, x, c, k):
        x = ((x.float() - self.mu) / self.sd).clamp(-6, 6)
        label = F.one_hot(c, 16).float()[:, None, None].expand(-1, x.size(1), x.size(2), -1)
        p = self.points(torch.cat([x, label], -1))
        region = self.area(torch.cat([p.amax(2), p.mean(2)], -1))
        obj = self.global_net(torch.cat([region.amax(1), region.mean(1)], -1))
        out = self.head(
            torch.cat([p, region[:, :, None].expand_as(p), obj[:, None, None].expand_as(p), label], -1)
        )
        return out.masked_fill(torch.arange(6, device=x.device) >= k[:, None, None, None], -1e4)


def field(idx, prob, inverse):
    """Map patch distributions and average support back to all sampled copies."""
    b, n = inverse.shape
    assert (idx.flatten(1).sort(1).values.diff(dim=1) > 0).all()
    assert torch.allclose(prob.sum(-1), torch.ones_like(prob[..., 0]), atol=1e-5)
    slot = idx.flatten(1)
    lookup = torch.full((b, n), -1, device=idx.device, dtype=torch.long)
    lookup.scatter_(1, slot, torch.arange(slot.size(1), device=idx.device)[None].expand_as(slot))
    at = lookup.gather(1, inverse)
    inside = at >= 0
    q = prob.flatten(1, 2).gather(1, at.clamp_min(0)[..., None].expand(-1, -1, 6))
    mean = prob.mean(2).gather(1, (at.clamp_min(0) // idx.size(2))[..., None].expand(-1, -1, 6))
    return q, mean, inside


def evidence(base, fields):
    q, mean, inside = fields
    conf, winner = q.max(-1)
    support = mean.gather(2, winner[..., None]).squeeze(2)
    peak = base.amax(1).gather(1, winner)
    # Reliable independent votes can overcome even a very weak prior.
    trust = conf.square() * (0.55 + 0.45 * support)
    rescue = torch.sigmoid((0.60 - peak) / 0.08) * trust
    return dict(q=q, mask=inside, trust=trust, rescue=rescue)


def fuse(base, signals, weight, boost):
    strength = signals["trust"] * weight
    w = (strength + boost * signals["rescue"]).clamp(max=0.95) * signals["mask"]
    return (1 - w[..., None]) * base + w[..., None] * signals["q"]
