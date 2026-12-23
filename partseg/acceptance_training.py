"""Refit the six-channel 40-D disagreement MLP using training objects only."""

import argparse

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils.ShapeNetDataLoader import PartNormalDataset
from partseg.experiment_utils import ROOT, ExperimentRun, file_sha256, write_csv
from partseg.partseg_engine import b_inference_precision, one_hot
from partseg.training_state import atomic_save


def parse_acceptance_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["pointnet_part_seg_b"], required=True)
    parser.add_argument("--normal", action="store_true", required=True)
    parser.add_argument("--b_base", default="normal_b", help="trained normal PointNet+B experiment")
    parser.add_argument("--log_dir", required=True, help="fresh output experiment")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=18, help="maximum holdout search duration")
    args = parser.parse_args(argv)
    if args.epoch < 1 or args.num_workers < 0:
        parser.error("Invalid epoch count or worker count")
    return args


class FixedTrain(PartNormalDataset):
    def __getitem__(self, index):
        return self.sample(index, fixed=True)[:3]


def single_point_gain(truth, original, idx, proposed, parts):
    """Scaled change in shape mIoU for each individual disagreement, holding other points fixed."""
    a, b, y = original[idx], proposed, truth[idx]
    tp = np.bincount(truth[truth == original], minlength=50)
    union = np.bincount(truth, minlength=50) + np.bincount(original, minlength=50) - tp

    def iou(t, u):
        return np.divide(t, u, out=np.ones_like(t, dtype=float), where=u > 0)

    change = (
        iou(tp[a] - (y == a), union[a] - (y != a))
        - iou(tp[a], union[a])
        + iou(tp[b] + (y == b), union[b] + (y != b))
        - iou(tp[b], union[b])
    )
    return np.clip(change * len(truth) / parts, -8, 8)


@torch.no_grad()
def collect(net, loader):
    from pointnet_part_seg_b import acceptance_features

    features, targets, gains, objects = [], [], [], []
    legal_counts = net.frozen.mask.sum(1).tolist()
    for x, c, truth in tqdm(loader, desc="Training disagreements"):
        fields = net.frozen(x.cuda().transpose(1, 2), one_hot(c, "cuda"))
        _, first, idx, _, b, *_ = fields
        proposals = b.argmax(-1)
        diff = first.gather(1, idx) != proposals
        features.append(acceptance_features(*fields)[diff].cpu())
        for original, ids, labels, use, gt, cat in zip(
            first.cpu().numpy(),
            idx.cpu().numpy(),
            proposals.cpu().numpy(),
            diff.cpu().numpy(),
            truth.numpy(),
            c.flatten().tolist(),
        ):
            pos, new = ids[use], labels[use]
            targets.append(np.where(gt[pos] == original[pos], 0, np.where(gt[pos] == new, 1, 2)))
            gains.append(single_point_gain(gt, original, pos, new, legal_counts[cat]))
            objects.append(np.full(len(pos), len(objects)))
    return (
        torch.cat(features).cuda(),
        torch.tensor(np.concatenate(targets), device="cuda").long(),
        torch.tensor(np.concatenate(gains), dtype=torch.float32, device="cuda"),
        np.concatenate(objects),
    )


def split_objects(ds):
    rng = np.random.default_rng(43012)
    hold = []
    for cat in ds.classes:
        group = [i for i, (c, _) in enumerate(ds.datapath) if c == cat]
        hold.extend(rng.permutation(group)[: max(1, len(group) // 10)])
    return sorted(map(int, hold))


def fit(x, y, gain, ids, epochs, validation, log):
    from pointnet_part_seg_b import AcceptanceMLP

    torch.manual_seed(493)
    net = AcceptanceMLP().to(x.device)
    subset = x[torch.as_tensor(ids, device=x.device)]
    net.mu.copy_(subset.mean(0))
    net.sd.copy_(subset.std(0).clamp_min(1e-3))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0005)

    def loss(batch):
        out = net.logits(x[batch])
        return F.cross_entropy(out[:, :3], y[batch]) + 0.15 * F.smooth_l1_loss(out[:, 3], gain[batch])

    history = []
    for epoch in range(1, epochs + 1):
        order = np.random.default_rng(501 + epoch).permutation(ids)
        total = x.new_zeros(())
        for batch in torch.as_tensor(order, device=x.device).split(2048):
            optimizer.zero_grad(set_to_none=True)
            value = loss(batch)
            value.backward()
            optimizer.step()
            total += value.detach() * len(batch)
        with torch.no_grad():
            hold = float(loss(validation)) if validation is not None else None
        if not torch.isfinite(total) or (hold is not None and not np.isfinite(hold)):
            raise FloatingPointError("Non-finite disagreement loss")
        history.append(dict(epoch=epoch, train=float(total) / len(ids), holdout=hold))
        log("epoch=%d loss=%.7f holdout=%s", epoch, history[-1]["train"], hold)
    return net, history


def train_acceptance(args):
    from pointnet_part_seg_b import get_model

    log = ROOT / "log/part_seg"
    dest = log / args.log_dir
    if dest.exists():
        raise FileExistsError("Choose a fresh --log_dir for acceptance training")
    path = log / args.b_base / "checkpoints/best_model.pth"
    base = torch.load(path, map_location="cpu", weights_only=True)
    ds = FixedTrain(
        ROOT / "data/shapenetcore_partanno_segmentation_benchmark_v0_normal",
        split="train",
        normal_channel=True,
        eval_seed=42,
        npoints=2048,
    )
    ds.cache_size = 0
    if (
        base.get("protocol") != "normal_b40"
        or not base["normal_channel"]
        or base["eval_sampling"] != ds.eval_sampling
        or base["split_fingerprints"] != ds.split_summary["membership_sha256"]
    ):
        raise ValueError("Expected the matching normal_b model and dataset")
    with b_inference_precision(), ExperimentRun(dest, "train", args) as run:
        model = get_model(50, normal_channel=True)
        model.load_state_dict(base["model_state_dict"])
        hold = split_objects(ds)
        run.update(
            source=file_sha256(path),
            data=ds.split_summary,
            eval_sampling=ds.eval_sampling,
            seed=493,
            holdout_ids=[ds.object_id(ds.datapath[i][1]) for i in hold],
        )
        x, y, gains, obj = collect(
            model.cuda().eval(), DataLoader(ds, batch_size=8, num_workers=args.num_workers)
        )
        mask = np.isin(obj, hold)
        _, search = fit(
            x,
            y,
            gains,
            np.flatnonzero(~mask),
            args.epoch,
            torch.as_tensor(np.flatnonzero(mask), device=x.device),
            run.logger.info,
        )
        epochs = min(search, key=lambda r: r["holdout"])["epoch"]
        net, refit = fit(x, y, gains, np.arange(len(x)), epochs, None, run.logger.info)
        for name, rows in (("selection", search), ("refit", refit)):
            write_csv(run.directory / f"{name}.csv", rows, ["epoch", "train", "holdout"])
        model.arb.load_state_dict(net.state_dict())
        run.update(disagreements=len(x), target_counts=y.bincount().tolist(), selected_epochs=epochs)
        base.update(
            model_state_dict=model.cpu().state_dict(),
            logging_run_id=run.run_id,
            acceptance_epochs=epochs,
            acceptance_selection="train_holdout",
        )
        target = dest / "checkpoints/best_model.pth"
        target.parent.mkdir()
        atomic_save(base, target)
        run.logger.info("Saved %s", target)
