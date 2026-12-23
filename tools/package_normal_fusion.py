"""Import the two independent normal experiments once. No source scripts are executed."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tools.build_xyz_bank import DATA, LOG, ROOT, PartNormalDataset, file_sha256
from pointnet_part_seg_b import get_model as LocalModel
from pointnet_part_seg_normal_fusion import get_model as NormalFusion


def save_new(bundle, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        torch.save(bundle, path)
        if target.exists():
            raise FileExistsError(f"Existing checkpoint protected: {target}")
        path.rename(target)
    print(target, file_sha256(target))


def package(local, source, visual, local_dir, fusion_dir):
    destinations = [LOG / name / "checkpoints/best_model.pth" for name in (local_dir, fusion_dir)]
    if destinations[0].resolve() == destinations[1].resolve() or any(p.exists() for p in destinations):
        raise FileExistsError("Choose two distinct new checkpoint destinations")
    hashes = {}

    def load(path, digest):
        if file_sha256(path) != digest:
            raise ValueError(f"Unexpected trained component: {path}")
        hashes[path.name] = digest
        return torch.load(path, weights_only=True, map_location="cpu")

    ds = PartNormalDataset(root=DATA, split="train", normal_channel=True, npoints=2048, eval_seed=42)
    parts = [ds.seg_classes[c] for c in ds.classes]
    lock = json.loads((local / "test_lock.json").read_text(encoding="utf8"))
    old = load(local / "mlp/checkpoints/best_model.pth", lock["files"]["mlp"])
    if (
        not old["normal_channel"]
        or old["eval_sampling"]["seed"] != 42
        or old["split_fingerprints"] != ds.split_summary["membership_sha256"]
    ):
        raise ValueError("Incompatible normal backbone")
    local_net = LocalModel(50, normal_channel=True)
    local_net.load_state_dict(old["model_state_dict"])
    if [a.nonzero().flatten().tolist() for a in local_net.frozen.mask] != parts:
        raise ValueError("Unexpected part mapping")
    common = dict(
        normal_channel=True,
        classes=list(ds.classes),
        parts=parts,
        split_fingerprints=old["split_fingerprints"],
        selection_split="val",
        eval_sampling=ds.eval_sampling,
        test_reused=True,
    )
    local_bundle = dict(
        common,
        model="pointnet_part_seg_b",
        model_state_dict=local_net.state_dict(),
        source_sha256=hashes.copy(),
        protocol="normal_b40",
        gate_fit="train",
    )

    # Import only the depth-image encoder and category heads. The normal gate and
    # normal reference bank never see an XYZ PointNet or its classifier outputs.
    meta = json.loads((visual / "visual.json").read_text(encoding="utf8"))
    if meta["train_ids"] != file_sha256(source / "chair_dino/train_ids.txt"):
        raise ValueError("Visual training sample list mismatch")
    encoder = load(visual / "cache/dinov2_vits14_pretrain.pth", meta["source"])
    net = NormalFusion(50, parts=parts, encoder=encoder)
    net.frozen.net.load_state_dict(local_net.frozen.net.state_dict())
    net.frozen.mask.copy_(local_net.frozen.mask)
    head = load(
        source / "normal_refiner_20261118/models/seed_42/final_epoch.pth",
        "c070c51fc33c75c95ab00b1c3208c8440daa9fc1b171981586fdeae24a54459c",
    )
    net.frozen.head.load_state_dict(head["state_dict"])
    for i, legal in enumerate(parts):
        mu, sd, states, k = load(visual / f"weights/visual_{i}.pt", meta["weights"][str(i)])
        if k != len(legal):
            raise ValueError("Wrong number of visual labels")
        net.visual.mean[i].copy_(mu)
        net.visual.std[i].copy_(sd)
        for classifier, state in zip(net.visual.heads[i], states, strict=True):
            classifier.load_state_dict(state)
    states = load(
        source / "chair_dino/retrieved.pt", "aeb9a6d085de1917049dc931e0a0c923b200c83ebdf733501b6a8765ece76058"
    )
    for model, state in zip(net.gates, states, strict=True):
        model.load_state_dict(state)
    fusion = dict(
        common,
        model="pointnet_part_seg_normal_fusion",
        encoder=encoder,
        protocol="normal_four",
        model_state_dict=net.state_dict(),
        source_sha256=hashes,
        gate_fit="val_all_1867",
        visual_train_sha256=meta["xyz"]["train"],
        gate_seeds=(42, 7, 123),
        gate_epochs=16,
    )
    save_new(local_bundle, destinations[0])
    save_new(fusion, destinations[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=LOG / "normals_local_gate_20261201")
    parser.add_argument("--source", type=Path, default=ROOT / "research")
    parser.add_argument("--visual", type=Path, help="Standalone DINOv2 encoder and visual heads directory")
    parser.add_argument("--local_dir", default="normal_b")
    parser.add_argument("--log_dir", default="normal_fusion")
    args = parser.parse_args()
    package(
        args.local,
        args.source,
        args.visual or args.source / "xyz_main_fusion_20261218",
        args.local_dir,
        args.log_dir,
    )
