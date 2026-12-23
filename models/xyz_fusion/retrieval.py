"""Class-conditioned train-only retrieval and reflection in XYZ space."""

import numpy as np
import torch
import torch.nn.functional as F


def backbone_digest(state):
    """Bind a train bank to one frozen feature extractor, independent of its gates."""
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if name.startswith("frozen.net."):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def describe(x, f):
    span = (x.amax(1) - x.amin(1)).clamp_min(1e-5)
    bins = ((x - x.amin(1, True)) / span[:, None] * 9).long().clamp(0, 8)
    code = bins[..., 0] * 81 + bins[..., 1] * 9 + bins[..., 2]
    grid = torch.zeros(len(x), 729, device=x.device)
    grid.scatter_add_(1, code, torch.ones_like(x[..., 0]))
    smooth = F.avg_pool3d(grid.view(-1, 1, 9, 9, 9), 3, 1, 1).flatten(1)
    blocks = [smooth.sqrt(), grid.sqrt(), f.mean(1), f.amax(1), span]
    return torch.cat([F.normalize(a) * w for a, w in zip(blocks, (1, 0.5, 1, 0.5, 0.7))], 1)


def embed(x, f, query):
    # Dot product is feature cosine minus half the squared aligned distance.
    low = x.amin(-2, True)
    pos = ((x - low) / (x.amax(-2, True) - low).clamp_min(0.01) - 0.5) * 1.7
    penalty = -0.5 * pos.square().sum(-1, True)
    terms = [penalty, torch.ones_like(penalty)]
    return F.pad(
        torch.cat([F.normalize(f.float(), dim=-1), pos, *(terms if query else reversed(terms))], -1), (0, 3)
    ).half()


def mirror(x):
    distances = torch.cdist(x, x).topk(6, largest=False).values[..., -1]
    scale = distances.cpu().median(1).values.to(x.device).clamp_min(0.005)
    axes = []
    for axis in (0, 2):
        coord = x[..., axis]
        center = (coord.amax(1) + coord.amin(1)) * 0.5
        for it in range(4):
            h = coord - center[:, None]
            reflected = x.clone()
            reflected[..., axis] = 2 * center[:, None] - coord
            d, idx = torch.cdist(reflected, x).min(2)
            opposite = h * h.gather(1, idx) < 0
            if it < 3:
                good = opposite & (d < scale[:, None] * 1.5)
                mids = (coord + coord.gather(1, idx)) * 0.5
                med = mids.masked_fill(~good, float("nan")).cpu().nanmedian(1).values.to(x.device)
                center = torch.where(good.sum(1) > 512, med, center)
        rel = d / scale[:, None]
        score = rel.clamp_max(2).mean(1)
        valid = opposite & (h.abs() > scale[:, None] * 0.5) & (rel <= 0.8) & (score[:, None] <= 0.75)
        axes.append((score, idx, valid * 0.5 * torch.exp(-2 * rel.square())))
    use_z = (axes[1][0] < axes[0][0])[:, None]
    return [torch.where(use_z, axes[1][i], axes[0][i]) for i in (1, 2)]


def pool_size(sim, gap):
    rank = torch.arange(sim.size(1), device=sim.device)[None]
    return ((sim >= sim[:, :1] - gap) | (rank < 3)).sum(1)


def retrieve(scores, labels, sim, spec):
    gap, temp, beta = spec
    logits = scores.float() * temp
    if beta:
        logits += beta * (sim - sim[:, :1])[..., None]
    if gap:
        limit = pool_size(sim, gap)
        rank = torch.arange(sim.size(1), device=sim.device)[None]
        logits.masked_fill_((rank >= limit[:, None])[..., None], -torch.inf)
    weights = logits.softmax(1)
    votes = weights.new_zeros(len(weights), weights.shape[2], 6)
    return votes.scatter_add_(2, labels.long().transpose(1, 2), weights.transpose(1, 2))


class ReferenceBank(torch.nn.Module):
    """Keep the descriptors on the device and memory-map the large point features."""

    def __init__(self, root):
        super().__init__()
        for name in ("features", "xyz", "labels"):
            setattr(self, name, np.load(root / f"{name}.npy", mmap_mode="r"))
        for name in ("categories", "descriptors"):
            self.register_buffer(name, torch.from_numpy(np.load(root / f"{name}.npy")), persistent=False)

    def match(self, query, index):
        xyz, f, y = (
            torch.from_numpy(a[index]).to(query.device) for a in (self.xyz, self.features, self.labels)
        )
        key = embed(xyz, f, False)
        values, matched = (query[:, None] @ key.transpose(-1, -2)).max(-1)
        return values, y.long().gather(2, matched)

    def five_votes(self, x, features, categories, index=None):
        """Only five references; explicit indices are for the matched random control."""
        if index is None:
            similarity = describe(x, features.float()) @ self.descriptors.T
            similarity.masked_fill_(categories[:, None] != self.categories[None], -torch.inf)
            index = similarity.topk(5).indices
        if (
            index.shape != (len(x), 5)
            or (index < 0).any()
            or (index >= len(self.categories)).any()
            or not (self.categories[index] == categories[:, None]).all()
        ):
            raise ValueError("Expected five same-category training references per object")
        scores, labels = self.match(embed(x, features, True), index.cpu().numpy())
        return retrieve(scores, labels, None, (0, 12, 0))

    def forward(self, x, features, categories):
        descriptor = describe(x, features.float())
        similarity = descriptor @ self.descriptors.T
        similarity.masked_fill_(categories[:, None] != self.categories[None], -torch.inf)
        nearest = similarity.topk(20).indices
        # Resolve tied similarities in the same order as the five-neighbor expert.
        five = similarity.topk(5).indices
        if not torch.equal(nearest[:, :5], five):
            for row, top in zip(nearest, five):
                if not torch.equal(row[:5], top):
                    remaining = row[~torch.isin(row, top)]
                    row.copy_(torch.cat((top, remaining[:15])))
        sim = similarity.gather(1, nearest) / 2.99
        query = embed(x, features, True)
        labels, scores = [], []
        for index in np.split(nearest.cpu().numpy(), 4, axis=1):
            values, matched_labels = self.match(query, index)
            scores.append(values)
            labels.append(matched_labels)
        votes = x.new_zeros(len(x), x.size(1), 6)
        weights = (scores[0].float() * 12).softmax(1)
        votes.scatter_add_(2, labels[0].transpose(1, 2), weights.transpose(1, 2))
        adaptive = retrieve(torch.cat(scores, 1), torch.cat(labels, 1), sim, (0.035, 50, 60))
        return votes, adaptive


def validate_bank(bank, dataset, checkpoint, *, normal=False):
    """Fail before inference if the train bank, protocol or category mapping changed."""
    import json
    from partseg.experiment_utils import file_sha256

    if not (bank / "manifest.json").is_file():
        raise FileNotFoundError(
            "Build the train bank with python -m tools.build_xyz_bank --log_dir " + bank.parent.name
        )
    manifest = json.loads((bank / "manifest.json").read_text(encoding="utf-8"))
    if (
        checkpoint["protocol"] != ("normal_four" if normal else "shared_shape")
        or checkpoint["normal_channel"] != normal
        or manifest.get("normal_channel", False) != normal
        or dataset.normal_channel != normal
        or (
            (normal or "backbone_sha256" in manifest)
            and manifest.get("backbone_sha256") != backbone_digest(checkpoint["model_state_dict"])
        )
        or (normal and manifest["files"]["xyz.npy"] != checkpoint["visual_train_sha256"])
        or dataset.eval_sampling != checkpoint["eval_sampling"]
        or manifest["count"] != 12105
        or manifest["train"] != dataset.split_summary["membership_sha256"]["train"]
        or manifest["sampling"] != checkpoint["eval_sampling"]
        or manifest["classes"] != list(dataset.classes)
        or checkpoint["classes"] != manifest["classes"]
        or manifest["parts"] != [dataset.seg_classes[k] for k in dataset.classes]
        or manifest["parts"] != checkpoint["parts"]
    ):
        raise ValueError("Fusion bank, input channels, sampling or checkpoint metadata differ")
    for name in ("xyz.npy", "labels.npy", "categories.npy", "descriptors.npy", "features.npy"):
        if file_sha256(bank / name) != manifest["files"][name]:
            raise ValueError(f"Incorrect reference bank digest for {name}")
