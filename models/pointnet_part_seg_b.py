"""Frozen PointNet, geometry refiner B and its class-independent acceptance policy."""
import torch
from torch import nn
from torch.nn import functional as F

from pointnet_part_seg import get_model as PointNet


def gather(points, index):
    batch_shape = (-1,) + (1,) * (index.ndim - 1)
    rows = torch.arange(len(points), device=points.device).view(batch_shape)
    return points[rows, index]


class GeometryHead(nn.Module):
    """The original 25,490-parameter B head. Keys match its trained checkpoint."""
    def __init__(self):
        super().__init__()
        self.geometry = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(261, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.delta = nn.Linear(64, 50)

    def forward(self, features, centers, probabilities, category, geometry, mask):
        local = self.geometry(geometry)
        inputs = torch.cat((features, centers, probabilities,
                            category[:, None].expand(-1, centers.size(1), -1),
                            local.max(2).values, local.mean(2)), dim=-1)
        baseline = torch.where(mask, probabilities.clamp_min(1e-12).log(), -1e4)
        return torch.where(mask, baseline + self.delta(self.trunk(inputs)), -1e4).softmax(-1)


class FrozenB(nn.Module):
    def __init__(self, normal_channel=False):
        super().__init__()
        self.net = PointNet(50, normal_channel=normal_channel)
        self.head = GeometryHead()
        # The complete checkpoint carries the legal-part mask in its training category order.
        self.register_buffer('mask', torch.zeros(16, 50, dtype=torch.bool))

    def forward(self, point_cloud, category, *, return_features=False):
        # Normals inform the backbone, never the distances or offsets of B.
        xyz = point_cloud[:, :3].transpose(1, 2).contiguous()
        raw, _, features = self.net.forward_with_features(point_cloud.contiguous(), category)
        legal = self.mask[category.argmax(-1)]
        probabilities = torch.zeros_like(raw)
        for j, mask in enumerate(legal):
            ids = mask.nonzero().flatten()
            values = raw[j, :, ids]
            probabilities[j, :, ids] = (values - values.logsumexp(-1, keepdim=True)).exp()
        confidence, first = probabilities.max(-1)
        candidates = confidence.argsort(dim=-1, stable=True)[:, :409]
        centers = gather(xyz, candidates)
        neighbors = torch.cdist(centers, xyz).argsort(dim=-1, stable=True)[:, :, :32]
        relative = gather(xyz, neighbors) - centers[:, :, None]
        distance = relative.square().sum(-1, keepdim=True).sqrt()
        geometry = torch.cat((relative, relative / distance.amax(-2, keepdim=True).clamp_min(1e-6),
                              distance), dim=-1)
        candidate_p = gather(probabilities, candidates)
        # B was trained on cached float16 features, converted back to float32 for its MLP.
        point_features = gather(features.transpose(1, 2), candidates).half().float()
        proposal = self.head(point_features, centers, candidate_p, category, geometry, legal[:, None])
        fields = probabilities, first, candidates, candidate_p, proposal, neighbors, centers, relative, distance[..., 0]
        return (fields, features.transpose(1, 2).half()) if return_features else fields


def acceptance_features(probabilities, first, candidates, candidate_p, proposal,
                        neighbors, centers, relative, distance):
    """Produce the 9 probability, 20 support and 11 geometry channels in training order."""
    def label_prob(scores, labels):
        return scores.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    def margin(scores):
        top = scores.topk(2, dim=-1).values
        return top[..., 0] - top[..., 1]

    def entropy(scores):
        return -(scores * scores.clamp_min(1e-8).log()).sum(-1)

    xyz_label = gather(first, candidates)
    b_max, b_label = proposal.max(-1)
    xyz_max = candidate_p.amax(-1)
    columns = [xyz_max, b_max, label_prob(candidate_p, b_label), label_prob(proposal, xyz_label),
               margin(candidate_p), margin(proposal), entropy(candidate_p), entropy(proposal),
               b_max - xyz_max]

    radius = distance.amax(-1, keepdim=True)
    weights = torch.exp(-distance / (radius * .5 + 1e-8)) * (distance > 1e-6).float()
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
    proposed_field = probabilities.scatter(1, candidates[..., None].expand_as(proposal), proposal)
    for field in (probabilities, proposed_field):
        neighbor_p = gather(field, neighbors)
        neighbor_label = neighbor_p.argmax(-1)
        mass = field.mean(1)
        label_fraction = F.one_hot(field.argmax(-1), 50).float().mean(1)
        for label in (xyz_label, b_label):
            near_label = label.unsqueeze(-1).expand_as(neighbors)
            support = label_prob(neighbor_p, near_label)
            columns.extend(((support * weights).sum(-1), ((neighbor_label == near_label) * weights).sum(-1),
                            support.std(-1, unbiased=neighbors.size(-1) > 1),
                            mass.gather(1, label), label_fraction.gather(1, label)))

    scaled = relative / (radius.unsqueeze(-1) + 1e-6)
    moment = scaled.transpose(-2, -1) @ scaled / neighbors.size(-1)
    columns.extend((distance.mean(-1), distance.std(-1, unbiased=neighbors.size(-1) > 1), radius.squeeze(-1),
                    (distance <= 1e-6).float().mean(-1), moment.diagonal(dim1=-2, dim2=-1).sum(-1),
                    moment.square().sum((-2, -1)), scaled.mean(-2).norm(dim=-1),
                    centers.norm(dim=-1), *centers.unbind(-1)))
    return torch.stack(columns, dim=-1)


class AcceptanceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu', torch.zeros(40))
        self.register_buffer('sd', torch.ones(40))
        self.net = nn.Sequential(nn.Linear(40, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 4))

    def logits(self, features):
        return self.net(((features - self.mu) / self.sd).clamp(-10, 10))

    def forward(self, features):
        logits = self.logits(features)
        # The fourth output predicted training-time IoU utility; only the first three form a posterior.
        posterior = logits[..., :3].softmax(-1)
        return posterior[..., 1] - posterior[..., 0] > 0.20


class get_model(nn.Module):
    def __init__(self, part_num, normal_channel=False, policy='learned'):
        super().__init__()
        if part_num != 50:
            raise ValueError('PointNet+B requires 50 output parts')
        if policy not in ('learned', 'legacy', 'baseline'):
            raise ValueError(f'Unknown B policy: {policy}')
        self.policy = policy
        self.frozen = FrozenB(normal_channel)
        self.arb = AcceptanceMLP()

    def decide(self, fields, policy):
        """Apply one policy to cached, identical PointNet and B predictions."""
        probabilities, _, candidates, candidate_p, proposal, *_ = fields
        if policy == 'baseline':
            return probabilities
        if policy == 'legacy':
            accept = proposal.amax(-1) >= candidate_p.amax(-1)
        elif policy == 'learned':
            accept = self.arb(acceptance_features(*fields))
        else:
            raise ValueError(f'Unknown B policy: {policy}')
        chosen = torch.where(accept.unsqueeze(-1), proposal, candidate_p)
        return probabilities.scatter(1, candidates.unsqueeze(-1).expand_as(chosen), chosen)

    def forward(self, point_cloud, category):
        category = category.reshape(len(point_cloud), 16)
        final = self.decide(self.frozen(point_cloud, category), self.policy)
        return final.clamp_min(torch.finfo(final.dtype).tiny).log(), None


class get_loss(nn.Module):
    def forward(self, scores, truth, features):
        return F.nll_loss(scores, truth)

