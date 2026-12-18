"""Frozen PointNet + B, four experts and geometric correction for XYZ inference."""

import math
import torch
from torch import nn
import torch.nn.functional as F

from pointnet_part_seg_b import FrozenB, acceptance_features, get_loss as get_loss
from xyz_fusion import gates, geometry, structure
from xyz_fusion.retrieval import ReferenceBank, mirror
from xyz_fusion.vision import VisualExpert


def close_labels(base, fused):
    """Reject the entire update if the proposed winner was absent before region fusion."""
    prior = base.argmax(-1)
    present = torch.zeros_like(base[:, 0], dtype=torch.bool).scatter_(1, prior, True)
    allowed = present.gather(1, fused.argmax(-1))
    return torch.where(allowed[..., None], fused, base)


class DisagreementGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(189))
        self.register_buffer("sd", torch.ones(189))
        self.net = nn.Sequential(
            nn.Linear(189, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4)
        )

    def forward(self, x, fields, initial, proposals):
        _, first, idx, _, b, *_ = fields
        labels = b.argmax(-1)
        i, j = (first.gather(1, idx) != labels).nonzero(as_tuple=True)
        if not len(i):
            return initial
        pos = idx[i, j]
        a, h = first[i, pos], labels[i, j]
        features = torch.cat(
            [
                acceptance_features(*fields)[i, j],
                F.one_hot(a, 50),
                F.one_hot(h, 50),
                gates.context_features(x, first, idx, labels, i, pos, a, h),
            ],
            1,
        )
        logits = self.net(((features - self.mu) / self.sd).clamp(-10, 10))
        posterior = logits[:, :3].softmax(-1)
        take = posterior[:, 1] - posterior[:, 0] > 0.05
        updated = initial.clone()
        updated[i[take], pos[take]] = proposals[i[take], pos[take]]
        return updated


class get_model(nn.Module):
    """Use only the sampled input, object category and original point indices."""

    def __init__(self, part_num, normal_channel=False, *, parts, encoder, bank=None):
        super().__init__()
        if part_num != 50 or normal_channel:
            raise ValueError("XYZ fusion requires three coordinates and 50 parts")
        self.frozen = FrozenB()
        self.visual = VisualExpert(encoder, parts)
        self.gates = nn.ModuleList([gates.network() for _ in range(3)])
        self.arb = DisagreementGate()
        self.patches = nn.ModuleList([geometry.PatchModel() for _ in range(3)])
        self.regions = nn.ModuleList([structure.Region() for _ in range(3)])
        self.bank = ReferenceBank(bank) if bank is not None else None
        self.register_buffer("lookup", torch.tensor([p + [-1] * (6 - len(p)) for p in parts]))
        self.register_buffer("weights", torch.zeros(16))
        for i, size in enumerate((20, 20, 17, 17)):
            self.register_buffer(f"scale_{i}", torch.zeros(size))
        self.requires_grad_(False)

    def experts(self, x, category):
        classes = category.argmax(1)
        fields, features = self.frozen(x.transpose(1, 2), category, return_features=True)
        raw, _, idx, _, patch, *_ = fields
        legal = self.lookup[classes]

        def local(probs):
            index = legal[:, None].clamp_min(0).expand(-1, probs.size(1), -1)
            return probs.gather(-1, index).masked_fill(legal[:, None] < 0, 0)

        p = local(raw)
        b = torch.zeros_like(p).scatter_(1, idx[..., None].expand(-1, -1, 6), local(patch))
        vote, adaptive = self.bank(x, features, classes)
        visual, views = self.visual(x, classes)
        inputs = gates.features(x, classes, p, b, visual, views, vote)
        return inputs, fields, p, b, adaptive

    def adjust_parts(self, x, source, p, legal):
        packed = structure.extract(x, p, source)
        # Only parts with at most 256 predicted points use the small-part heads.
        i, j = ((legal >= 0) & (packed["obj"][..., 0] < math.log1p(256.5))).nonzero(as_tuple=True)
        if not len(i):
            return p
        obj, pt = packed["obj"][i, j], packed["point"][i, j]
        scales = [getattr(self, f"scale_{k}") for k in range(4)]
        o, t = structure.normalize(obj, pt, legal[i, j], scales)
        scores = [m(o, t) for m in self.regions]
        existence, local = [torch.stack(values).sigmoid().mean(0) for values in zip(*scores)]
        terms = structure.correction_terms(
            p, pt[..., 0], local, existence, i, j, packed["index"][i, j].long(), packed["inverse"].long()
        )
        return structure.adjust(p, terms, 0.25, 5.0, 1.0)

    def forward(self, point_cloud, category, source):
        if self.training:
            raise RuntimeError("Use eval() for the frozen XYZ fusion pipeline")
        if point_cloud.shape[1:] != (3, 2048) or source.shape != (len(point_cloud), 2048):
            raise ValueError("Expected XYZ [B,3,2048] and original sample indices [B,2048]")
        if self.bank is None:
            raise RuntimeError("Missing the train reference bank")
        x = point_cloud.transpose(1, 2).contiguous()
        category = category.reshape(len(x), 16)
        classes = category.argmax(1)
        legal = self.lookup[classes]
        inputs, fields, p, b, adaptive = self.experts(x, category)
        four, _ = gates.mix(*inputs, self.gates)
        prev = self.arb(x, fields, p, b)
        w = (self.weights[classes] * 1.2).clamp(max=0.65)[:, None, None]
        merged = 0.5 * ((1 - w) * prev + w * adaptive) + 0.5 * four

        # A single reflection after equal-weight fusion of the two branches.
        pair, alpha = mirror(x)
        row = torch.arange(len(x), device=x.device)[:, None]
        merged = merged + alpha[..., None] * (merged[row, pair] - merged)
        base = self.adjust_parts(x, source, merged, legal)

        index, geo, inv = geometry.propose(x, source)
        k = (legal >= 0).sum(1)
        votes = torch.stack([m(geo.half(), classes, k).softmax(-1) for m in self.patches]).mean(0)
        evidence = geometry.evidence(base, geometry.field(index, votes, inv))
        final = close_labels(base, geometry.fuse(base, evidence, 0.65, 1.5))
        # Index 50 absorbs the padded local slots without overwriting part zero.
        global_ids = legal.masked_fill(legal < 0, 50)
        out = x.new_zeros(len(x), 2048, 51).scatter_(2, global_ids[:, None].expand_as(final), final)
        return out[:, :, :50].clamp_min(torch.finfo(out.dtype).tiny).log(), None


def validate_bank(bank, dataset, checkpoint):
    """Fail before inference if the train bank, protocol or category mapping changed."""
    import json
    from partseg.experiment_utils import file_sha256

    if not (bank / "manifest.json").is_file():
        raise FileNotFoundError(
            "Build the train bank with python -m tools.build_xyz_bank --log_dir " + bank.parent.name
        )
    manifest = json.loads((bank / "manifest.json").read_text(encoding="utf-8"))
    if (
        checkpoint["protocol"] != "shared_shape"
        or manifest["count"] != 12105
        or manifest["train"] != dataset.split_summary["membership_sha256"]["train"]
        or manifest["sampling"] != checkpoint["eval_sampling"]
        or manifest["classes"] != list(dataset.classes)
        or checkpoint["classes"] != manifest["classes"]
        or manifest["parts"] != [dataset.seg_classes[k] for k in dataset.classes]
        or manifest["parts"] != checkpoint["parts"]
    ):
        raise ValueError("XYZ fusion bank and checkpoint metadata differ")
    for name in ("xyz.npy", "labels.npy", "categories.npy", "descriptors.npy", "features.npy"):
        if file_sha256(bank / name) != manifest["files"][name]:
            raise ValueError(f"Incorrect reference bank digest for {name}")
