"""Six orthographic XYZ depth views and DINOv2 ViT-S/14 point projection."""

import torch
from torch import nn
import torch.nn.functional as F


def encode(x, s):
    def linear(x, p):
        return F.linear(x, s[p + ".weight"], s[p + ".bias"])

    def norm(x, p):
        return F.layer_norm(x, (384,), s[p + ".weight"], s[p + ".bias"], 1e-6)

    a = (
        F.conv2d(x, s["patch_embed.proj.weight"], s["patch_embed.proj.bias"], stride=14)
        .flatten(2)
        .transpose(1, 2)
    )
    pos = s["pos_embed"]
    grid = pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
    pos2 = (
        F.interpolate(grid.float(), scale_factor=(24.1 / 37, 24.1 / 37), mode="bicubic", align_corners=False)
        .flatten(2)
        .transpose(1, 2)
    )
    x = torch.cat([s["cls_token"].expand(len(x), -1, -1), a], 1) + torch.cat([pos[:, :1], pos2], 1)
    for j in range(12):
        p = f"blocks.{j}."
        q, k, v = (
            linear(norm(x, p + "norm1"), p + "attn.qkv").reshape(len(x), 577, 3, 6, 64).permute(2, 0, 3, 1, 4)
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(len(x), 577, 384)
        x = x + linear(y, p + "attn.proj") * s[p + "ls1.gamma"]
        x = (
            x
            + linear(F.gelu(linear(norm(x, p + "norm2"), p + "mlp.fc1")), p + "mlp.fc2") * s[p + "ls2.gamma"]
        )
    return F.normalize(norm(x, "norm")[:, 1:].float(), dim=-1)


def render(xyz, s):
    device = xyz.device
    angles = xyz.new_tensor([(0, 0), (0.78, 0.28), (1.57, 0), (2.5, 0.35), (3.9, -0.3), (5.4, 0.55)])
    a, b = angles.T[:, :, None]
    ca, sa, cb, sb = a.cos(), a.sin(), b.cos(), b.sin()
    dy, dx = torch.meshgrid(
        torch.arange(-4, 5, device=device), torch.arange(-4, 5, device=device), indexing="ij"
    )
    off = (dy * 336 + dx)[dy.square() + dx.square() <= 16]
    mean = xyz.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = xyz.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    x, y, z = xyz[:, None].unbind(-1)
    u = x * ca + z * sa
    q = z * ca - x * sa
    v = -y * cb + q * sb
    dep = q * cb + y * sb

    def span(t):
        return t.amax(-1, True) - t.amin(-1, True)

    scale = (324 / torch.maximum(span(u), span(v))).clamp(max=163.5)

    def pix(t):
        return ((t - (t.amax(-1, True) + t.amin(-1, True)) / 2) * scale + 168).round().long().flatten(0, 1)

    U, V = pix(u), pix(v)
    idx = V * 336 + U
    dep = dep.flatten(0, 1)
    n = len(idx)
    depth = torch.full((n, 336**2), -10.0, device=xyz.device)
    depth.scatter_reduce_(
        1, (idx[:, :, None] + off).flatten(1), dep[:, :, None].expand(-1, -1, len(off)).flatten(1), "amax"
    )
    vis = (depth.gather(1, idx) - dep < 0.025).reshape(-1, 6, 2048)
    im = (145 - 90 * depth).clamp(0, 255).floor().view(n, 1, 336, 336) / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = encode((im - mean) / std, s)
    g = f[torch.arange(n, device=xyz.device)[:, None], V // 14 * 24 + U // 14].reshape(-1, 6, 2048, 384)
    return F.normalize((g * vis[..., None]).sum(1), dim=-1).half(), vis.sum(1).byte()


class VisualExpert(nn.Module):
    """Frozen encoder weights are bundled separately from the learned ShapeNet heads."""

    def __init__(self, encoder, parts):
        super().__init__()
        self.keys = list(encoder)
        for i, key in enumerate(self.keys):
            self.register_buffer(f"vit_{i}", encoder[key].float(), persistent=False)
        self.register_buffer("mean", torch.zeros(16, 384))
        self.register_buffer("std", torch.ones(16, 384))
        self.heads = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, len(ids))
                        )
                        for _ in range(3)
                    ]
                )
                for ids in parts
            ]
        )

    def forward(self, xyz, categories):
        weights = {key: getattr(self, f"vit_{i}") for i, key in enumerate(self.keys)}
        features, visible = render(xyz, weights)
        output = xyz.new_zeros(len(xyz), 2048, 6)
        for label in categories.unique().tolist():
            use = categories == label
            x = (features[use].float() - self.mean[label]) / self.std[label]
            q = torch.stack([m(x).softmax(-1) for m in self.heads[label]]).mean(0)
            output[use, :, : q.size(-1)] = q
        return output, visible.float()[..., None]
