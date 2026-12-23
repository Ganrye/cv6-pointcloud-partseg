"""Build a train-only retrieval bank for one frozen PointNet backbone."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from data_utils.ShapeNetDataLoader import PartNormalDataset
from partseg.experiment_utils import ROOT, file_sha256
from partseg.partseg_engine import b_inference_precision

sys.path.insert(0, str(ROOT / "models"))
from pointnet_part_seg_b import FrozenB
from xyz_fusion.retrieval import backbone_digest, describe

LOG = ROOT / "log/part_seg"
DATA = ROOT / "data/shapenetcore_partanno_segmentation_benchmark_v0_normal"


@torch.no_grad()
def build(directory, checkpoint):
    if directory.exists():
        raise FileExistsError(f"Existing bank protected: {directory}")
    normal = checkpoint["normal_channel"]
    data = PartNormalDataset(root=DATA, split="train", normal_channel=normal, npoints=2048, eval_seed=42)
    data.cache_size = 0
    if len(data) != 12105 or data.split_summary["membership_sha256"] != checkpoint["split_fingerprints"]:
        raise ValueError("Reference bank requires the original de-duplicated train split")
    net = FrozenB(normal).net
    weights = checkpoint["model_state_dict"]
    net.load_state_dict(
        {k[len("frozen.net.") :]: v for k, v in weights.items() if k.startswith("frozen.net.")}
    )
    net.cuda().eval()
    classes = list(data.classes)
    labels = [data.seg_classes[name] for name in classes]
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        target = Path(tmp) / "bank"
        target.mkdir()
        n = len(data)
        features = np.lib.format.open_memmap(
            target / "features.npy", mode="w+", dtype="float16", shape=(n, 2048, 128)
        )
        xyz = np.empty((n, 2048, 3), dtype="float32")
        truth = np.empty((n, 2048), dtype="uint8")
        cats = np.empty(n, dtype="int64")
        descriptors = []
        for start in range(0, n, 32):
            sl = slice(start, start + 32)
            batch = []
            for i in range(start, min(start + 32, n)):
                points, category, parts, _ = data.sample(i, fixed=True)
                batch.append(points)
                xyz[i], cats[i] = points[:, :3], category[0]
                local = parts - labels[cats[i]][0]
                if local.min() < 0 or local.max() >= len(labels[cats[i]]):
                    raise ValueError(f"Invalid training label at {i}")
                truth[i] = local
            x = torch.from_numpy(np.stack(batch)).cuda()
            c = torch.from_numpy(cats[sl]).cuda()
            f = (
                net.forward_with_features(x.transpose(1, 2).contiguous(), F.one_hot(c, 16).float())[2]
                .transpose(1, 2)
                .half()
            )
            features[sl] = f.cpu().numpy()
            descriptors.append(describe(x[:, :, :3].contiguous(), f.float()).cpu().numpy())
            if start % 1024 == 0:
                print("Indexed", start + len(x), "/", n, flush=True)
        features.flush()
        del features
        for key, array in dict(
            xyz=xyz, labels=truth, categories=cats, descriptors=np.concatenate(descriptors)
        ).items():
            np.save(target / (key + ".npy"), array)
        manifest = dict(
            normal_channel=normal,
            backbone_sha256=backbone_digest(weights),
            classes=classes,
            parts=labels,
            train=data.split_summary["membership_sha256"]["train"],
            sampling=data.eval_sampling,
            count=n,
            files={p.name: file_sha256(p) for p in sorted(target.glob("*.npy"))},
        )
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        target.rename(directory)
    print("Training bank ready:", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_dir", default="xyz_fusion")
    parser.add_argument(
        "--backbone", type=Path, help="PointNet+B checkpoint. Defaults to the packaged fusion model."
    )
    args = parser.parse_args()
    run = LOG / args.log_dir
    path = args.backbone or run / "checkpoints/best_model.pth"
    with b_inference_precision():
        torch.set_num_threads(4)
        build(run / "bank", torch.load(path, map_location="cpu", weights_only=True))
