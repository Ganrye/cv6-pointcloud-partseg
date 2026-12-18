"""One-time import of trained components. Evaluation needs only the resulting experiment."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tools.build_xyz_bank import DATA, LOG, ROOT, PartNormalDataset, file_sha256
from pointnet_part_seg_fusion import get_model


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def package(source, destination):
    target = destination / "checkpoints/best_model.pth"
    if target.exists():
        raise FileExistsError(f"Checkpoint protected: {target}")
    sha = {}

    def load(path, digest):
        if file_sha256(path) != digest:
            raise ValueError(f"Unexpected weights: {path}")
        sha[path.name] = digest
        return torch.load(path, map_location="cpu", weights_only=True)

    fusion = source / "xyz_main_fusion_20261218"
    weights = read(fusion / "gate.json")["weights"]
    retrieval = read(source / "xyz_retrieval_20261217/lock.json")
    spatial = source / "xyz_structure_20261217"
    shape = read(spatial / "selection.json")
    geo = source / "xyz_geo_proposals_20261217/cache"
    patches = read(geo / "trained.json")["weights"]
    data = PartNormalDataset(root=DATA, split="train", npoints=2048, eval_seed=42)
    parts = [data.seg_classes[name] for name in data.classes]
    base = load(LOG / "pointnet_xyz_b/checkpoints/best_model.pth", shape["hashes"]["best_model.pth"])
    if (
        base["normal_channel"]
        or base["split_fingerprints"] != data.split_summary["membership_sha256"]
        or retrieval["classes"] != list(data.classes)
    ):
        raise ValueError("Input type, split or category order mismatch")

    encoder = load(fusion / "cache/dinov2_vits14_pretrain.pth", read(fusion / "visual.json")["source"])
    model = get_model(50, parts=parts, encoder=encoder)
    model.frozen.load_state_dict(
        {k[7:]: v for k, v in base["model_state_dict"].items() if k.startswith("frozen.")}
    )
    for i, labels in enumerate(parts):
        if model.frozen.mask[i].nonzero().flatten().tolist() != labels:
            raise ValueError("Incompatible legal parts")
        name = f"visual_{i}.pt"
        mu, sd, states, k = load(fusion / "weights" / name, weights[name])
        if k != len(labels):
            raise ValueError(f"Wrong number of classes for {name}")
        model.visual.mean[i].copy_(mu)
        model.visual.std[i].copy_(sd)
        for head, state in zip(model.visual.heads[i], states, strict=True):
            head.load_state_dict(state)
    model.weights.copy_(torch.tensor(retrieval["grouped"]))
    model.arb.load_state_dict(
        load(
            source / "gate_iou_20261217/cache/context_labels_493.pt", shape["hashes"]["context_labels_493.pt"]
        )
    )
    for net, seed in zip(model.gates, (42, 7, 123), strict=True):
        name = f"four_{seed}.pt"
        net.load_state_dict(load(fusion / "weights" / name, weights[name]))
    for net, seed in zip(model.patches, (493, 494, 495), strict=True):
        name = f"patch_{seed}.pt"
        net.load_state_dict(load(geo / name, patches[name]))
    region = load(spatial / "cache/shape.pt", shape["models"]["shape.pt"])
    for net, state in zip(model.regions, region["states"], strict=True):
        net.load_state_dict(state)
    for i, stats in enumerate(region["stats"]):
        getattr(model, f"scale_{i}").copy_(stats)

    bundle = dict(
        model="pointnet_part_seg_fusion",
        model_state_dict=model.state_dict(),
        encoder=encoder,
        classes=list(data.classes),
        parts=parts,
        normal_channel=False,
        selection_split="val",
        split_fingerprints=base["split_fingerprints"],
        eval_sampling=data.eval_sampling,
        protocol="shared_shape",
        source_sha256=sha,
        gate_fit="val_tune_930",
        test_reused=True,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / target.name
        torch.save(bundle, path)
        path.rename(target)
    print(target, file_sha256(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "research")
    parser.add_argument("--log_dir", default="xyz_fusion")
    args = parser.parse_args()
    package(args.source, LOG / args.log_dir)
