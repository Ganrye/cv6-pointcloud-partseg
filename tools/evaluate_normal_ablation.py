"""Paired six-channel ablations on test or the local model's original val review subset."""

import argparse
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from tools.build_xyz_bank import LOG, DATA, PartNormalDataset, file_sha256
from partseg.experiment_utils import ExperimentRun, write_csv, write_json
from partseg.partseg_engine import b_inference_precision, one_hot, SegmentationMetrics
from partseg.fusion_training import calibration_indices
from pointnet_part_seg_b import get_model as Local
from pointnet_part_seg_normal_fusion import get_model as Fusion, random_references, validate_bank
from xyz_fusion import gates
from xyz_fusion.retrieval import backbone_digest, mirror


def paired_intervals(groups, delta, small_delta, count, draws=5000):
    """Stratify by class. A resampled object carries all its small parts with it."""
    rng = np.random.default_rng(42)
    totals = np.zeros((4, draws))
    for ids in groups:
        indexes = rng.choice(ids, (draws, len(ids)))
        d = delta[indexes]
        totals[0] += d.sum(1) / len(delta)
        totals[1] += d.mean(1) / len(groups)
        totals[2] += small_delta[indexes].sum(1)
        totals[3] += count[indexes].sum(1)
    keep = totals[3] > 0
    if not keep.any():
        raise ValueError("No small parts in the bootstrap sample")
    totals[2, keep] /= totals[3, keep]
    return np.percentile(totals[:3, keep], [2.5, 97.5], axis=1).T * 100


def metrics(dataset, labels, truth, outputs, dest, review=None):
    names = list(dataset.classes)
    ids = [dataset.object_id(path) for _, path in dataset.datapath]
    if review is not None:
        ids = [ids[i] for i in review]
    if len(ids) != len(labels) or len(set(ids)) != len(ids):
        raise ValueError("Unexpected number or order of validation/test objects")
    groups = [np.flatnonzero(labels == dataset.classes[k]) for k in names]
    scores, details, arrays = [], [], {}
    for name, pred in outputs.items():
        stats = SegmentationMetrics(dataset)
        # Use the same legal-label and missing-part conventions as test_partseg.py.
        for i in range(0, len(labels), 32):
            s = slice(i, i + 32)
            stats.update(np.eye(50, dtype=np.uint8)[pred[s]], truth[s], labels[s], ids[s])
        summary, categories = stats.summary()
        parts = stats.part_rows
        small = [r for r in parts if 0 < r["gt_points"] <= 102]
        count, total = defaultdict(int), defaultdict(float)
        for r in small:
            count[r["object_id"]] += 1
            total[r["object_id"]] += r["iou"]
        if not small or (review is None and len(small) != 681):
            raise ValueError("Unexpected test sampling or small-part count")
        arrays[name] = (np.array([s["iou"] for s in stats.shapes]), np.array([total[i] for i in ids]))
        scores.append(
            dict(
                model=name,
                instance=summary["instance_miou"] * 100,
                category=summary["class_miou"] * 100,
                small=sum(total.values()) * 100 / len(small),
                accuracy=summary["accuracy"] * 100,
                missed=sum(r["pred_points"] == 0 for r in small),
                false_parts=sum(r["gt_points"] == 0 and r["pred_points"] > 0 for r in parts),
                **{k: categories[k]["iou"] * 100 for k in names},
            )
        )
        details.extend(dict(model=name, **s) for s in stats.shapes)
    write_csv(dest / "scores.csv", scores, list(scores[0]))
    write_csv(dest / "per_shape.csv", details, list(details[0]))
    counts = np.array([count[i] for i in ids])
    pairs = [("legacy", "normal"), ("mlp", "legacy"), ("mlp", "normal")]
    if review is None:
        pairs.append(("retrieved", "three"))
        pairs.extend(
            ("retrieved_sym", ref) for ref in ("retrieved", "three_sym", "random_sym", "feature_sym")
        )
    comparisons = []
    for model, ref in pairs:
        a, b = outputs[model] == truth, outputs[ref] == truth
        delta, small_delta = (x - y for x, y in zip(arrays[model], arrays[ref]))
        ci = paired_intervals(groups, delta, small_delta, counts)
        changes = [delta.mean(), np.mean([delta[g].mean() for g in groups]), small_delta.sum() / counts.sum()]
        for metric, value, (lo, hi) in zip(("instance", "category", "small"), changes, ci):
            comparisons.append(
                dict(
                    model=model,
                    reference=ref,
                    metric=metric,
                    delta=value * 100,
                    low=lo,
                    high=hi,
                    fixed=int((a & ~b).sum()),
                    harmed=int((~a & b).sum()),
                )
            )
    write_csv(dest / "paired.csv", comparisons, list(comparisons[0]))
    return scores


def networks(weights):
    result = {}
    for name in ("three", "random", "feature"):
        nets = torch.nn.ModuleList([gates.network(3 if name == "three" else 4) for _ in range(3)])
        for net, state in zip(nets, weights[name], strict=True):
            net.load_state_dict(state)
        result[name] = nets.cuda().eval()
    return result


@torch.no_grad()
def local_predictions(local, x, category):
    fields = local.frozen(x.transpose(1, 2), category)
    policies = {"normal": "baseline", "legacy": "legacy", "mlp": "learned"}
    return {name: local.decide(fields, policy).argmax(-1) for name, policy in policies.items()}


@torch.no_grad()
def predict(model, local, controls, x, category, refs):
    pred = local_predictions(local, x, category)

    (f, probs, valid), random = model.paired_experts(x, category, refs)
    feature_only = valid.clone()
    feature_only[..., 3] = False
    modes = dict(
        three=(f[..., :65], probs[..., :3, :], valid[..., :3]),
        retrieved=(f, probs, valid),
        feature=(f, probs, feature_only),
        random=random,
    )
    pair, alpha = mirror(x[:, :, :3].contiguous())
    row = torch.arange(len(x), device=x.device)[:, None]
    legal = model.lookup[category.argmax(1)]
    for name, inputs in modes.items():
        prob, _ = gates.mix(*inputs, model.gates if name == "retrieved" else controls[name])
        sym = prob + alpha[..., None] * (prob[row, pair] - prob)
        pred[name] = legal.gather(1, prob.argmax(-1))
        pred[name + "_sym"] = legal.gather(1, sym.argmax(-1))
    return {k: v.cpu().numpy().astype(np.uint8) for k, v in pred.items()}


def review_local(args):
    """Only B was selected on the other 930 objects. Do not evaluate val-fitted gates here."""
    folder = LOG / args.local
    path = folder / "checkpoints/best_model.pth"
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    ds = PartNormalDataset(DATA, split="val", normal_channel=True, npoints=2048, eval_seed=42)
    tune = set(calibration_indices([c for c, _ in ds.datapath]))
    ids = [i for i in range(len(ds)) if i not in tune]
    if (
        (len(tune), len(ids)) != (930, 937)
        or ckpt.get("protocol") != "normal_b40"
        or not ckpt["normal_channel"]
        or ckpt["split_fingerprints"] != ds.split_summary["membership_sha256"]
        or ckpt["eval_sampling"] != ds.eval_sampling
    ):
        raise ValueError("Expected the normal B protocol and 937 validation review objects")
    with b_inference_precision(), ExperimentRun(folder, "review", args) as record:
        record.update(
            inputs=[file_sha256(path)],
            split="val",
            selection_seed=120103,
            eval_sampling=ds.eval_sampling,
            bootstrap_seed=42,
            draws=5000,
            objects=len(ids),
            points=len(ids) * 2048,
        )
        net = Local(50, normal_channel=True)
        net.load_state_dict(ckpt["model_state_dict"])
        net.cuda().eval()
        outputs = defaultdict(list)
        labels, truth = [], []
        loader = DataLoader(Subset(ds, ids), batch_size=8, num_workers=args.num_workers)
        for x, c, y in tqdm(loader, desc="Local validation review"):
            for name, pred in local_predictions(net, x.cuda(), one_hot(c, "cuda")).items():
                outputs[name].append(pred.cpu().numpy().astype(np.uint8))
            labels.append(c.numpy().ravel())
            truth.append(y.numpy())
        scores = metrics(
            ds,
            np.concatenate(labels),
            np.concatenate(truth),
            {k: np.concatenate(v) for k, v in outputs.items()},
            record.directory,
            review=ids,
        )
        write_json(record.directory / "ablation.json", scores)
        for row in scores:
            record.logger.info("%s validation review instance=%.4f", row["model"], row["instance"])


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.review_local:
        return review_local(args)
    folders = [LOG / n for n in (args.log_dir, args.local, args.controls)]
    paths = [p / "checkpoints/best_model.pth" for p in folders]
    base, local, controls = [torch.load(p, weights_only=True, map_location="cpu") for p in paths]
    ds = PartNormalDataset(DATA, split="test", normal_channel=True, npoints=2048, eval_seed=42)
    if len(ds) != 2874 or "control_gates" not in controls:
        raise ValueError("Expected the full test set and gates trained with --fit_controls")
    if any(
        not b["normal_channel"]
        or b["split_fingerprints"] != ds.split_summary["membership_sha256"]
        or b["eval_sampling"] != ds.eval_sampling
        for b in (base, local, controls)
    ):
        raise ValueError("Normal experiment input, split or sampling mismatch")
    if len({backbone_digest(b["model_state_dict"]) for b in (base, local, controls)}) != 1:
        raise ValueError("The frozen normal backbones differ")
    if base["source_sha256"] != controls["source_sha256"]:
        raise ValueError("Controls require identical upstream sources")
    bank = LOG / base.get("bank_experiment", args.log_dir) / "bank"
    validate_bank(bank, ds, base)
    with b_inference_precision(), ExperimentRun(folders[0], "test", args) as record:
        record.update(
            test_reused=True,
            inputs=[file_sha256(p) for p in paths],
            eval_sampling=ds.eval_sampling,
            script=file_sha256(__file__),
            control_fit=controls["gate_fit"],
            bootstrap_seed=42,
            draws=5000,
        )
        model = Fusion(50, parts=base["parts"], encoder=base["encoder"], bank=bank)
        model.load_state_dict(base["model_state_dict"])
        mlp = Local(50, normal_channel=True)
        mlp.load_state_dict(local["model_state_dict"])
        rng = np.random.default_rng()
        rng.bit_generator.state = controls["control_rng"]
        ids = random_references(model.bank.categories, ds, rng)
        control = networks(controls["control_gates"])
        model.cuda().eval()
        mlp.cuda().eval()
        outputs = defaultdict(list)
        labels, truth, offset = [], [], 0
        for x, c, y in tqdm(DataLoader(ds, batch_size=8, num_workers=args.num_workers), desc="Paired test"):
            refs = ids[offset : offset + len(x)].cuda()
            result = predict(model, mlp, control, x.cuda(), one_hot(c, "cuda"), refs)
            for k, v in result.items():
                outputs[k].append(v)
            labels.append(c.numpy().ravel())
            truth.append(y.numpy())
            offset += len(x)
        outputs = {k: np.concatenate(v) for k, v in outputs.items()}
        scores = metrics(ds, np.concatenate(labels), np.concatenate(truth), outputs, record.directory)
        write_json(record.directory / "ablation.json", scores)
        record.update(objects=offset, points=offset * 2048, metrics="scores.csv", pairwise="paired.csv")
        for r in scores:
            record.logger.info(
                "%s instance=%.4f class=%.4f small=%.4f", r["model"], r["instance"], r["category"], r["small"]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_dir", default="normal_fusion")
    parser.add_argument("--local", default="normal_b")
    parser.add_argument(
        "--review_local",
        action="store_true",
        help="only compare the three local policies on val review (937 objects)",
    )
    parser.add_argument("--controls", default="normal_fusion_refit")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--gpu", default="0")
    run(parser.parse_args())
