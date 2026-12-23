"""Export all presentation pages from the two independently evaluated fusion routes."""

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.viewer.export_p3_html import analyze, export, pack_cloud, read_run, representative_ids
from tools.viewer.view_p3 import ROOT, load_arrays, read_csv


LOG = ROOT / "log/part_seg"
MODELS = [
    ["基线", "PointNet 基线", "仅 XYZ"],
    ["MLP", "局部复判 + MLP", "PointNet 初判 · 40 维 MLP 裁决"],
    ["四专家", "四专家门控与双分支几何融合", "仅 XYZ · 统一镜像校正与小部件概率调节"],
    ["基线", "PointNet 基线", "XYZ + 法向量"],
    ["MLP", "局部复判 + MLP", "XYZ + 法向量 · 40 维 MLP 裁决"],
    ["四专家", "四专家门控与镜像校正", "XYZ + 法向量 · 同类检索与多视角预测"],
]
ROUTES = ["仅 XYZ", "XYZ + 法向量"]
PAIRS = [[0, 2], [3, 5]]
TABLES = [[0, 1, 2], [3, 4, 5]]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def latest_run(experiment, policy=None, *, normal=False):
    """Use a completed fixed-point run that saved all predictions for this policy."""
    for path in sorted((LOG / experiment / "evaluations").glob("*/config.json"), reverse=True):
        config = read_json(path)
        args = config["args"]
        if (
            config["status"] == "completed"
            and args.get("normal") == normal
            and not args.get("no_mirror", False)
            and args.get("b_policy") == policy
            and args.get("eval_seed") == 42
            and args.get("num_votes") == 1
            and (path.parent / "all_predictions/manifest.csv").is_file()
        ):
            return path.parent
    raise FileNotFoundError(
        f"Run test_partseg.py --log_dir {experiment} --save_all_predictions "
        + ("--normal " if normal else "")
        + (f"--b_policy {policy} " if policy else "")
        + "--eval_seed 42"
    )


def collect(paths):
    if len(paths) != len(MODELS):
        raise ValueError("Expected baseline, local MLP and fusion for each route")
    refs = [read_json(p / "metrics.json") for p in paths]
    for (base, local, final), protocol in zip(TABLES, ("shared_shape", "normal_four"), strict=True):
        if (
            refs[base].get("b_policy") != "baseline"
            or refs[local].get("b_policy") != "learned"
            or refs[base]["checkpoint_sha256"] != refs[local]["checkpoint_sha256"]
            or refs[final]["fusion"]["protocol"] != protocol
            or (protocol == "normal_four" and refs[final].get("mirror") is not True)
        ):
            raise ValueError(f"Incompatible baseline, MLP or fusion run for {protocol}")
    evaluations = [read_run(path, i >= 3) for i, path in enumerate(paths)]
    protocol, entries, _ = evaluations[0]
    ids = sorted(entries)
    if (
        len(ids) != 2874
        or protocol[0]["seed"] != 42
        or protocol[1] != 1
        or any(cfg != protocol or rows.keys() != entries.keys() for cfg, rows, _ in evaluations)
    ):
        raise ValueError("Expected 2,874 aligned fixed-point evaluations")
    parts = {}
    for row in read_csv(paths[0] / "analysis/per_shape_parts.csv"):
        parts.setdefault(row["category"], set()).add(int(row["part"]))
    classes = sorted(parts)
    categories = np.asarray([classes.index(entries[oid]["category"]) for oid in ids])
    xyz = np.empty((len(ids), 2048, 3), dtype=np.float32)
    truth = np.empty((len(ids), 2048), dtype=np.uint8)
    predictions = [np.empty_like(truth) for _ in MODELS]
    totals = {(c, k): [[0, 0.0, 0, 0] for _ in MODELS] for c in classes for k in sorted(parts[c])}
    runs = [{} for _ in MODELS]
    counts, records = {}, {}
    correct_count = np.zeros(len(MODELS), dtype=np.int64)
    small_iou = np.zeros(len(MODELS))
    missed = np.zeros(len(MODELS), dtype=np.int64)
    small_n = 0
    for i, oid in enumerate(ids):
        category = entries[oid]["category"]
        clouds = [load_arrays(path, run[1][oid]) for path, run in zip(paths, evaluations, strict=True)]
        rows = [run[2][oid] for run in evaluations]
        values, correct = analyze(oid, category, clouds, rows, sorted(parts[category]), totals)
        xyz[i], truth[i] = clouds[0]["points"], clouds[0]["truth"]
        for pred, cloud in zip(predictions, clouds, strict=True):
            pred[i] = cloud["prediction"]
        correct_count += np.sum(correct, axis=1)
        for k in sorted(parts[category]):
            gt = truth[i] == k
            if 0 < gt.sum() <= 102:
                found = np.stack([p[i] == k for p in predictions])
                small_iou += (found & gt).sum(1) / (found | gt).sum(1)
                missed += ~found.any(1)
                small_n += 1
        for run, value in zip(runs, values):
            run[oid] = dict(category=category, iou=value)
        changes = [
            [int((~correct[a] & correct[b]).sum()), int((correct[a] & ~correct[b]).sum())] for a, b in PAIRS
        ]
        counts[category] = counts.get(category, 0) + 1
        records[oid] = dict(
            object_id=oid, category=category, number=counts[category], scores=values, changes=changes
        )

    summary = []
    for j, run in enumerate(runs):
        scores = np.array([r["iou"] for r in run.values()])
        summary.append(
            dict(
                instance=float(scores.mean()),
                accuracy=float(correct_count[j] / truth.size),
                category=float(np.mean([scores[categories == c].mean() for c in range(16)])),
                small=float(small_iou[j] / small_n),
                missed=int(missed[j]),
                absent_fp=sum(stats[j][3] for stats in totals.values()),
            )
        )
    fields = dict(
        instance="instance_miou",
        category="class_miou",
        accuracy="accuracy",
        small="small_part_miou",
        missed="small_part_missed",
        absent_fp="absent_part_false_positives",
    )
    if small_n != 681:
        raise ValueError("Unexpected number of small parts")
    for path, scores, reference in zip(paths, summary, refs, strict=True):
        for k, field in fields.items():
            if abs(scores[k] - reference[field]) > 1e-8:
                raise ValueError(f"{path}: recomputed {field} disagrees with saved metrics")
    print("Verified six predictions for 2,874 objects", [r["instance"] for r in summary], flush=True)
    meta = dict(
        pairs=PAIRS,
        tables=TABLES,
        models=MODELS,
        routes=ROUTES,
        metrics=summary,
        parts=[dict(category=c, part=k, stats=stats) for (c, k), stats in sorted(totals.items())],
        total=len(ids),
        small=small_n,
        method="shared_shape",
        runIds=[p.name for p in paths],
    )
    return meta, records, runs, xyz, truth, predictions


def write_fusion(bundle, out, per_category):
    meta, records, runs, xyz, truth, predictions = bundle
    ids = list(records)

    selected = representative_ids(runs[0], runs[2], per_category)
    lookup = {oid: i for i, oid in enumerate(ids)}
    samples = []
    for slot, oid in enumerate(sorted(selected)):
        i = lookup[oid]
        samples.append(records[oid])
        encoded = pack_cloud(xyz[i], truth[i], [p[i] for p in predictions])
        out.write(f'<script id="cloud-{slot}" type="application/octet-stream">{encoded}</script>\n')
    data = dict(meta, objects=samples)
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    out.write(
        '<script id="gallery-index" type="application/json">'
        + encoded.replace("<", r"\u003c")
        + "</script>\n"
    )
    print(f"{len(samples)}/{len(ids)} objects")


def write_demo(bundle, target):
    """Preserve the compact, synchronous demo format with the two fusion predictions."""
    meta, records, runs, xyz, truth, predictions = bundle
    indices = [i for pair in PAIRS for i in pair]
    groups = {}
    for i, oid in enumerate(records):
        delta = runs[2][oid]["iou"] - runs[0][oid]["iou"]
        groups.setdefault(records[oid]["category"], []).append((delta, oid, i))
    categories = {}
    for name, entries in groups.items():
        entries.sort()
        cases = []
        for rank in (-1, (len(entries) - 1) // 2, 0):
            _, oid, i = entries[rank]
            coords = np.rint(xyz[i].clip(-1, 1) * 32767).astype("<i2")
            labels = np.stack([truth[i], *(predictions[j][i] for j in indices)])
            data = base64.b64encode(coords.tobytes() + labels.tobytes()).decode("ascii")
            cases.append(dict(id=oid, data=data))
        categories[name] = dict(
            parts=[p["part"] for p in meta["parts"] if p["category"] == name], cases=cases
        )
    data = dict(
        total=meta["total"],
        metrics=[[meta["metrics"][i][k] for k in ("instance", "category", "small")] for i in indices],
        models=[MODELS[b][1:] for _, b in PAIRS],
        runIds=[meta["runIds"][i] for i in indices],
        categories=categories,
    )
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        staged.write_text(
            "// XYZ int16 LE, GT, XYZ baseline/fusion, normal baseline/fusion (uint8).\n"
            "const dataset = "
            + json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + ";\n",
            encoding="utf8",
            newline="\n",
        )
        staged.replace(target)


def export_all(bundle):
    from tools.viewer.export_pages import export_pages

    full = ROOT / "log/p3_viewer/index.html"
    export(bundle, ROOT / "docs/index.html", 10, writer=write_fusion)
    export(bundle, full, 0, writer=write_fusion)
    export(bundle, ROOT / "deliverables/现场演示.html", 5, writer=write_fusion)
    with TemporaryDirectory(dir=ROOT / "deliverables") as tmp:
        from shutil import copyfile

        copyfile(full, Path(tmp) / "full.html")
        (Path(tmp) / "full.html").replace(ROOT / "deliverables/p3_gallery_full.html")
    write_demo(bundle, ROOT / "assets/demo_samples.js")
    export_pages()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/index.html")
    parser.add_argument("--per-category", type=int, default=10, help="0 embeds all test objects")
    parser.add_argument("--log_dir", default="xyz_fusion", help="fusion experiment with exported predictions")
    parser.add_argument(
        "--normal_log_dir", default="normal_fusion", help="six-channel fusion with mirror enabled"
    )
    parser.add_argument(
        "--all-pages",
        action="store_true",
        help="refresh the demo, Pages, full and offline galleries together",
    )
    args = parser.parse_args()
    if (
        args.per_category < 0
        or args.output.suffix.lower() != ".html"
        or args.output.resolve() == ROOT / "assets/p3_gallery.html"
    ):
        parser.error("Choose a non-negative limit and a separate HTML output")
    paths = [
        latest_run("pointnet_xyz_b", "baseline"),
        latest_run("pointnet_xyz_b", "learned"),
        latest_run(args.log_dir),
        latest_run("normal_b", "baseline", normal=True),
        latest_run("normal_b", "learned", normal=True),
        latest_run(args.normal_log_dir, normal=True),
    ]
    bundle = collect(paths)
    if args.all_pages:
        export_all(bundle)
    else:
        export(bundle, args.output, args.per_category, writer=write_fusion)
