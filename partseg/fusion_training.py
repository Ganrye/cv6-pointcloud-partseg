"""Refit the gate ensemble on 930 XYZ or 1,867 normal-route validation objects."""

import argparse
import importlib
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
    parser.add_argument(
        "--model", required=True, choices=["pointnet_part_seg_fusion", "pointnet_part_seg_normal_fusion"]
    )
    parser.add_argument("--normal", action="store_true", help="required for six-channel fusion")
    parser.add_argument(
        "--fit_controls",
        action="store_true",
        help="also fit three, feature-only and random gates for the normal ablation",
    )
    parser.add_argument("--fusion_base", help="frozen experiment under log/part_seg")
    parser.add_argument("--log_dir", required=True, help="new output experiment")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epoch", type=int, default=16, help="epochs per gate, seeds 42, 7, 123")
    parser.add_argument("--learning_rate", type=float, default=0.003)
    parser.add_argument(
        "--batch_size", type=int, default=32, help="gate fit batch size, expert inference uses 8"
    )
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.normal != (args.model == "pointnet_part_seg_normal_fusion"):
        parser.error("use --normal exactly for pointnet_part_seg_normal_fusion")
    if args.fit_controls and not args.normal:
        parser.error("--fit_controls requires normal fusion")
    args.fusion_base = args.fusion_base or ("normal_fusion" if args.normal else "xyz_fusion")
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
def collect(model, loader, random_ids=None):
    batches = []
    random_batches = []
    offset = 0
    for xyz, classes, labels in tqdm(loader, desc="Frozen experts"):
        c = classes.flatten().long().cuda()
        x = xyz.cuda()
        category = F.one_hot(c, 16).float()
        local = labels.cuda().long() - model.lookup[c, :1]
        if random_ids is None:
            features, prob, mask = model.experts(x, category)[0]
        else:
            ids = random_ids[offset : offset + len(x)].to(x.device)
            (features, prob, mask), extra = model.paired_experts(x, category, ids)
            rp = extra[1].gather(-1, local[:, :, None, None].expand(-1, -1, 4, 1)).squeeze(-1)
            random_batches.append((extra[0][..., 65:].cpu(), rp[..., 3:].cpu()))
            offset += len(x)
        target_prob = prob.gather(-1, local[:, :, None, None].expand(-1, -1, 4, 1)).squeeze(-1)
        batches.append((features.cpu(), target_prob.cpu(), mask.cpu()))
    standard = tuple(torch.cat(column) for column in zip(*batches))
    result = {"retrieved": standard}
    if random_ids is not None:
        x, prob, valid = standard
        rx, rp = (torch.cat(col) for col in zip(*random_batches))
        result["three"] = (x[..., :65], prob[..., :3], valid[..., :3])
        no_vote = valid.clone()
        no_vote[..., 3] = False
        result["feature"] = (x, prob, no_vote)
        result["random"] = (torch.cat([x[..., :65], rx], -1), torch.cat([prob[..., :3], rp], -1), valid)
    return result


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
    from xyz_fusion.gates import network

    module = importlib.import_module(args.model)

    destination = LOG / args.log_dir
    target = destination / "checkpoints/best_model.pth"
    if destination.exists():
        raise FileExistsError("Choose a fresh --log_dir for gate training")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The DINOv2 depth encoder requires CUDA BF16 support")
    path = LOG / args.fusion_base / "checkpoints/best_model.pth"
    base = torch.load(path, map_location="cpu", weights_only=True)
    if base["model"] != args.model or base["normal_channel"] != args.normal:
        raise ValueError("A packaged fusion checkpoint with matching input channels is required")
    bank_name = base.get("bank_experiment", args.fusion_base)
    bank = LOG / bank_name / "bank"
    val = PartNormalDataset(
        root=ROOT / "data/shapenetcore_partanno_segmentation_benchmark_v0_normal",
        split="val",
        normal_channel=args.normal,
        npoints=2048,
        eval_seed=42,
    )
    indices = (
        list(range(len(val)))
        if args.normal
        else calibration_indices([category for category, _ in val.datapath])
    )
    if (
        len(indices) != (1867 if args.normal else 930)
        or val.split_summary["membership_sha256"] != base["split_fingerprints"]
    ):
        raise ValueError("Invalid calibration split")
    module.validate_bank(bank, val, base)
    seeds = (42, 7, 123)
    with b_inference_precision(), ExperimentRun(destination, "train", args) as run:
        run.update(
            source=file_sha256(path),
            gate_seeds=seeds,
            calibration_split="val",
            calibration_seed=None if args.normal else 120103,
            calibration_ids=[val.object_id(val.datapath[i][1]) for i in indices],
        )
        model = module.get_model(
            50, normal_channel=args.normal, parts=base["parts"], encoder=base["encoder"], bank=bank
        )
        model.load_state_dict(base["model_state_dict"])
        loader = DataLoader(Subset(val, indices), batch_size=8, num_workers=args.num_workers)
        base.pop("control_gates", None)
        base.pop("control_rng", None)
        random_ids = None
        if args.fit_controls:
            rng = np.random.default_rng(42)
            random_ids = module.random_references(model.bank.categories, val, rng)
            base["control_rng"] = rng.bit_generator.state
        datasets = collect(model.cuda().eval(), loader, random_ids)
        history = []
        for mode, data in datasets.items():
            inputs = tuple(t.cuda() for t in data)
            run.logger.info("Fitting %s on %d validation objects", mode, len(indices))
            for i, seed in enumerate(seeds):
                torch.manual_seed(seed)
                gate = network(inputs[1].size(-1)).cuda()
                rows = fit_gate(
                    gate, inputs, args.epoch, args.batch_size, args.learning_rate, seed, run.logger.info
                )
                history.extend(dict(mode=mode, **row) for row in rows)
                if mode == "retrieved":
                    model.gates[i].load_state_dict(gate.state_dict())
                else:
                    base.setdefault("control_gates", {}).setdefault(mode, []).append(gate.cpu().state_dict())
            del inputs
        write_csv(run.directory / "gate_loss.csv", history, ["mode", "seed", "epoch", "loss", "lr"])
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
