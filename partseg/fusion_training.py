"""Refit just the three final XYZ gates using the original stratified calibration subset."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data_utils.ShapeNetDataLoader import PartNormalDataset
from partseg.experiment_utils import ExperimentRun, file_sha256, write_csv
from partseg.partseg_engine import b_inference_precision
from partseg.training_state import atomic_save

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "log/part_seg"


def parse_fusion_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["pointnet_part_seg_fusion"])
    parser.add_argument("--fusion_base", default="xyz_fusion", help="frozen experiment under log/part_seg")
    parser.add_argument("--log_dir", required=True, help="new output experiment")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epoch", type=int, default=16, help="epochs per gate, seeds 42, 7, 123")
    parser.add_argument("--learning_rate", type=float, default=0.003)
    parser.add_argument(
        "--batch_size", type=int, default=32, help="gate fit batch size, expert inference uses 8"
    )
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args(argv)
    if min(args.epoch, args.batch_size, args.learning_rate) <= 0 or args.num_workers < 0:
        parser.error("invalid epochs, batch size, rate or workers")
    return args


def calibration_indices(categories):
    # Same deterministic split used when the fusion rule was selected.
    rng = np.random.default_rng(120103)
    selected = []
    categories = np.asarray(categories)
    for name in np.unique(categories):
        group = rng.permutation(np.flatnonzero(categories == name))
        selected.extend(group[: len(group) // 2])
    return sorted(map(int, selected))


@torch.no_grad()
def collect(model, loader):
    batches = []
    for xyz, classes, labels in tqdm(loader, desc="Frozen experts"):
        c = classes.flatten().long().cuda()
        x = xyz.cuda()
        features, prob, mask = model.experts(x, F.one_hot(c, 16).float())[0]
        local = labels.cuda().long() - model.lookup[c, :1]
        target_prob = prob.gather(-1, local[:, :, None, None].expand(-1, -1, 4, 1)).squeeze(-1)
        batches.append((features, target_prob, mask))
    return tuple(torch.cat(column) for column in zip(*batches))


def fit_gate(net, inputs, epochs, batch_size, rate, seed, log):
    x, prob, valid = inputs
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    history = []
    for epoch in range(epochs):
        total = x.new_zeros(())
        for batch in torch.randperm(len(x), device=x.device).split(batch_size):
            weights = net(x[batch]).masked_fill(~valid[batch], -1e5).softmax(-1)
            loss = -(weights * prob[batch]).sum(-1).clamp_min(1e-8).log().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite gate loss")
        mean = total.item() / len(x)
        history.append(dict(seed=seed, epoch=epoch + 1, loss=mean, lr=optimizer.param_groups[0]["lr"]))
        log("gate seed=%d epoch=%d NLL=%.7f", seed, epoch + 1, mean)
        schedule.step()
    return history


def train_fusion(args):
    from pointnet_part_seg_fusion import get_model, validate_bank
    from xyz_fusion.gates import network

    destination = LOG / args.log_dir
    target = destination / "checkpoints/best_model.pth"
    if destination.exists():
        raise FileExistsError("Choose a fresh --log_dir for gate training")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The DINOv2 depth encoder requires CUDA BF16 support")
    path = LOG / args.fusion_base / "checkpoints/best_model.pth"
    base = torch.load(path, map_location="cpu", weights_only=True)
    if base["model"] != args.model or base["normal_channel"]:
        raise ValueError("A packaged XYZ fusion checkpoint is required")
    bank_name = base.get("bank_experiment", args.fusion_base)
    bank = LOG / bank_name / "bank"
    val = PartNormalDataset(
        root=ROOT / "data/shapenetcore_partanno_segmentation_benchmark_v0_normal",
        split="val",
        npoints=2048,
        eval_seed=42,
    )
    indices = calibration_indices([category for category, _ in val.datapath])
    if len(indices) != 930 or val.split_summary["membership_sha256"] != base["split_fingerprints"]:
        raise ValueError("Invalid calibration split")
    validate_bank(bank, val, base)
    seeds = (42, 7, 123)
    with b_inference_precision(), ExperimentRun(destination, "train", args) as run:
        run.update(
            source=file_sha256(path),
            gate_seeds=seeds,
            calibration_split="val",
            calibration_seed=120103,
            calibration_ids=[val.object_id(val.datapath[i][1]) for i in indices],
        )
        model = get_model(50, parts=base["parts"], encoder=base["encoder"], bank=bank)
        model.load_state_dict(base["model_state_dict"])
        loader = DataLoader(Subset(val, indices), batch_size=8, num_workers=args.num_workers)
        inputs = collect(model.cuda().eval(), loader)
        history = []
        for i, seed in enumerate(seeds):
            torch.manual_seed(seed)
            gate = network().cuda()
            history.extend(
                fit_gate(gate, inputs, args.epoch, args.batch_size, args.learning_rate, seed, run.logger.info)
            )
            model.gates[i].load_state_dict(gate.state_dict())
        write_csv(run.directory / "gate_loss.csv", history, ["seed", "epoch", "loss", "lr"])
        base.update(
            model_state_dict=model.cpu().state_dict(),
            bank_experiment=bank_name,
            logging_run_id=run.run_id,
            gate_epochs=args.epoch,
            gate_seeds=seeds,
        )
        target.parent.mkdir(exist_ok=True)
        atomic_save(base, target)
        run.logger.info("Saved %s", target)
