"""Evaluate the three existing PointNet checkpoints. No optimizer or training steps."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--check-only",
    action="store_true",
    help="Validate all inputs on CPU and exit without inference or writes",
)
for flag, help_text in [
    ("source", "P2 source tree at 83f7577 with model_change.patch applied"),
    ("data", "ShapeNetPart directory containing train_test_split/"),
    ("xyz", "XYZ checkpoint (epoch 133)"),
    ("normal", "Raw normals checkpoint (epoch 123)"),
    ("invt", "Inverse transpose + normalization checkpoint (epoch 198)"),
    ("out", "New output directory, separate from the archive"),
]:
    parser.add_argument("--" + flag, required=True, type=Path, help=help_text)
opts = parser.parse_args()
here = opts.out.resolve()
if here.exists():
    parser.error("Choose a new --out directory to avoid mixing predictions.")
run = opts.source.resolve()
archive = Path(__file__).resolve().parents[2] / "results"
paths = {"xyz": opts.xyz, "normal": opts.normal, "invT": opts.invt}
for f in [
    *paths.values(),
    run / "partseg_engine.py",
    run / "models/pointnet_part_seg.py",
    opts.data / "synsetoffset2category.txt",
]:
    if not f.is_file():
        parser.error(f"File not found: {f}")
# Load the pinned P2 implementation rather than the current fusion entry points.
sys.path[:0] = [str(run), str(run / "models")]
import pointnet_part_seg as net  # noqa: E402
from data_utils.ShapeNetDataLoader import PartNormalDataset  # noqa: E402
from partseg_engine import SegmentationMetrics, one_hot  # noqa: E402


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def log(*args):
    s = time.strftime("%H:%M:%S") + " " + " ".join(map(str, args))
    print(s, flush=True)
    if opts.check_only:
        return
    with (here / "progress.log").open("a", encoding="utf8") as f:
        print(s, file=f)


def read(p):
    with torch.serialization.safe_globals(
        [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("uint32")),
            np._core.multiarray.scalar,
            type(np.dtype("float64")),
            type(np.dtype("int64")),
        ]
    ):
        return torch.load(p, map_location="cpu", weights_only=True)


def savejson(p, d):
    p.with_suffix(".tmp").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf8")
    p.with_suffix(".tmp").replace(p)


def readjson(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


started = time.perf_counter()
if not __debug__:
    parser.error("Run without -O to enable protocol checks.")
if not opts.check_only and not torch.cuda.is_available():
    parser.error("CUDA is required for inference.")
torch.set_num_threads(4)
device = torch.device("cpu" if opts.check_only else "cuda")
ds = PartNormalDataset(
    root=opts.data, npoints=2048, split="test", normal_channel=True, eval_seed=42
)
ids = [ds.object_id(path) for _, path in ds.datapath]
cats = [c for c, _ in ds.datapath]
assert len(set(ids)) == len(ds) == 2874
reference = readjson(archive / "p2_normal_alignment/summary.json")
recorded = readjson(archive / "p2_sampling45/protocol.json")
ref = {k: reference["metrics"]["XYZ" if k == "xyz" else k] for k in paths}
assert ds.split_summary["membership_sha256"] == recorded["split"]
assert ds.eval_sampling["method"] == recorded["sampling"]
for key, file in paths.items():
    if sha(file) != recorded["weights"][key]["sha256"]:
        raise ValueError(f"Checkpoint does not match published {key} weights")
raw = here / "raw"
if not opts.check_only:
    raw.mkdir(parents=True, exist_ok=False)
info = dict(
    torch=torch.__version__,
    cuda=torch.version.cuda,
    gpu=None if opts.check_only else torch.cuda.get_device_name(),
    numpy=np.__version__,
    python=platform.python_version(),
    batch=16,
    split=ds.split_summary["membership_sha256"],
    sampling=ds.eval_sampling["method"],
    training_seed=42,
    weights={},
    parts=ds.seg_classes,
    source={
        p.relative_to(run).as_posix(): sha(p)
        for p in [
            run / "models/pointnet_part_seg.py",
            run / "models/pointnet_utils.py",
            run / "partseg_engine.py",
            run / "data_utils/ShapeNetDataLoader.py",
        ]
    },
)
models = {}
for k, p in paths.items():
    ck = read(p)
    assert (
        ck["split_fingerprints"] == info["split"]
        and ck["selection_split"] == "val"
        and ck["eval_sampling"] == ds.eval_sampling
    )
    assert ck["training_args"]["seed"] == 42 and ck["normal_channel"] == (k != "xyz")
    assert int(ck["epoch"]) + 1 == dict(xyz=133, normal=123, invT=198)[k]
    m = net.get_model(50, normal_channel=k != "xyz")
    if not hasattr(m, "inverse_normals") or not hasattr(m, "fallback_count"):
        raise ValueError(
            "Apply results/p2_normal_alignment/model_change.patch to the P2 source copy."
        )
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m.inverse_normals = k == "invT"
    models[k] = m.eval().to(device)
    info["weights"][k] = dict(epoch=int(ck["epoch"]) + 1, path=p.name, sha256=sha(p))
    del ck
    log(k, "loaded", info["weights"][k]["epoch"])
if opts.check_only:
    print("OK: weights, selection epochs, split, model and sampler. No inference performed.")
    sys.exit(0)
savejson(here / "protocol.json", info)
np.savez(raw / "objects.npz", ids=ids, categories=cats)


@torch.inference_mode()
def assess(n, seed):
    t = time.perf_counter()
    ds.npoints = n
    ds.eval_seed = seed
    ds.eval_sampling.update(npoints=n, seed=seed)
    meters = {k: SegmentationMetrics(ds) for k in models}
    for m in models.values():
        m.fallback_count.zero_()
    outputs = {k: np.empty((len(ids), n), dtype="uint8") for k in ["truth", *models]}
    pos = 0
    dig = hashlib.sha256()
    for b, (x, lab, y) in enumerate(
        torch.utils.data.DataLoader(ds, batch_size=16, num_workers=0, shuffle=False)
    ):
        sl = slice(pos, pos + len(x))
        outputs["truth"][sl] = y.numpy()
        dig.update(x.numpy().tobytes())
        cl = one_hot(lab, device)
        for k, m in models.items():
            inp = (x[:, :, :3].contiguous() if k == "xyz" else x).to(device).transpose(1, 2)
            scores = m(inp, cl)[0]
            assert torch.isfinite(scores).all()
            outputs[k][sl] = np.stack(
                meters[k].update(scores.cpu().numpy(), y.numpy(), lab.numpy().reshape(-1), ids[sl])
            )
        pos += len(x)
        if (b + 1) % 60 == 0:
            log(seed, n, pos, "objects", round(time.perf_counter() - t, 1), "s")
    assert pos == 2874
    records = []
    for k, met in meters.items():
        summ, category = met.summary()
        assert summ["objects"] == 2874 and summ["points"] == n * 2874
        if n == 2048 and seed == 42:
            for col in ["accuracy", "instance_miou", "class_miou"]:
                assert abs(summ[col] - ref[k][col]) < 0.00005, (k, col, summ[col], ref[k][col])
        records.append(
            dict(
                model=k,
                n=n,
                seed=seed,
                **summ,
                category=category,
                fallback=int(models[k].fallback_count.item()),
            )
        )
    stem = f"n{n}_s{seed}"
    np.savez_compressed(raw / (stem + ".npz"), **outputs)
    elapsed = time.perf_counter() - t
    log(
        "DONE",
        seed,
        n,
        round(elapsed, 2),
        "seconds",
        *[f"{r['model']}={r['instance_miou'] * 100:.5f}%" for r in records],
    )
    savejson(
        raw / (stem + ".json"), dict(seconds=elapsed, input_sha256=dig.hexdigest(), records=records)
    )


for seed in range(42, 47):
    for n in (2048, 1024, 512):
        assess(n, seed)
log(
    "Finished all 45 evaluations",
    round(time.perf_counter() - started, 1),
    "s",
    torch.cuda.max_memory_allocated(),
)
