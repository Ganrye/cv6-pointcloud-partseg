"""Six-channel PointNet with dedicated B, visual, retrieval and mirrored fusion."""

import numpy as np
import torch
from torch import nn

from pointnet_part_seg_b import FrozenB, get_loss as get_loss
from xyz_fusion import gates
from xyz_fusion.retrieval import ReferenceBank, mirror, validate_bank as _validate_bank
from xyz_fusion.vision import VisualExpert


def validate_bank(bank, dataset, checkpoint):
    _validate_bank(bank, dataset, checkpoint, normal=True)


def random_references(train_categories, dataset, rng):
    """Reproduce the random same-class control, in split and class order, without GT."""
    train = train_categories.cpu().numpy()
    query = np.array([dataset.classes[c] for c, _ in dataset.datapath])
    ids = np.empty((len(query), 5), dtype=np.int64)
    for cat in sorted(dataset.classes.values()):
        candidates = np.flatnonzero(train == cat)
        for row in np.flatnonzero(query == cat):
            ids[row] = rng.choice(candidates, 5, replace=False)
    return torch.from_numpy(ids)


def correct(x, probabilities):
    pair, alpha = mirror(x)
    row = torch.arange(len(x), device=x.device)[:, None]
    return probabilities + alpha[..., None] * (probabilities[row, pair] - probabilities)


class get_model(nn.Module):
    """The four-expert path never consumes 40-D decisions or three-channel features."""

    def __init__(self, part_num, normal_channel=True, *, parts, encoder, bank=None, use_mirror=True):
        super().__init__()
        if part_num != 50 or not normal_channel:
            raise ValueError("Normal fusion requires XYZ + normals and 50 parts")
        self.frozen = FrozenB(normal_channel=True)
        self.visual = VisualExpert(encoder, parts)
        self.gates = nn.ModuleList([gates.network() for _ in range(3)])
        self.bank = ReferenceBank(bank) if bank is not None else None
        self.use_mirror = use_mirror
        self.register_buffer("lookup", torch.tensor([p + [-1] * (6 - len(p)) for p in parts]))
        self.requires_grad_(False)

    def sources(self, points, category):
        """Only the six-channel backbone reads surface directions."""
        if points.shape[1:] != (2048, 6):
            raise ValueError("Expected 2048 points with six channels")
        x = points[:, :, :3].contiguous()
        classes = category.argmax(1)
        fields, features = self.frozen(points.transpose(1, 2), category, return_features=True)
        p, b = gates.local_probabilities(fields, self.lookup[classes])
        visual, views = self.visual(x, classes)
        return (x, classes, p, b, visual, views), features

    def experts(self, points, category):
        sources, features = self.sources(points, category)
        x, classes = sources[:2]
        vote = self.bank.five_votes(x, features, classes)
        return (gates.features(*sources, vote),)

    def paired_experts(self, points, category, random_ids):
        sources, features = self.sources(points, category)
        x, classes = sources[:2]
        votes = [self.bank.five_votes(x, features, classes, idx) for idx in (None, random_ids)]
        return tuple(gates.features(*sources, vote) for vote in votes)

    def forward(self, point_cloud, category):
        if self.training:
            raise RuntimeError("Use eval() for frozen experts")
        if self.bank is None:
            raise RuntimeError("Missing the normal train reference bank")
        points = point_cloud.transpose(1, 2).contiguous()
        category = category.reshape(len(points), 16)
        inputs = self.experts(points, category)[0]
        prob, _ = gates.mix(*inputs, self.gates)
        if self.use_mirror:
            prob = correct(points[..., :3].contiguous(), prob)
        legal = self.lookup[category.argmax(1)]
        ids = legal.masked_fill(legal < 0, 50)
        result = points.new_zeros(len(points), 2048, 51).scatter_(2, ids[:, None].expand_as(prob), prob)
        return result[:, :, :50].clamp_min(torch.finfo(result.dtype).tiny).log(), None
