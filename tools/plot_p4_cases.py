"""Render frozen diagnostic cases from paired prediction exports on the CPU.

Only NumPy and Matplotlib are required. This module never imports the training
engine or loads model checkpoints. Case IDs are frozen by the supplied CSV;
scores are recomputed from the two supplied evaluations, not copied from it.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


# ShapeNetPart's same category/part protocol as data_utils/ShapeNetDataLoader.py.
PARTS = {
    "Airplane": [0, 1, 2, 3], "Bag": [4, 5], "Cap": [6, 7],
    "Car": [8, 9, 10, 11], "Chair": [12, 13, 14, 15],
    "Earphone": [16, 17, 18], "Guitar": [19, 20, 21], "Knife": [22, 23],
    "Lamp": [24, 25, 26, 27], "Laptop": [28, 29],
    "Motorbike": [30, 31, 32, 33, 34, 35], "Mug": [36, 37],
    "Pistol": [38, 39, 40], "Rocket": [41, 42, 43],
    "Skateboard": [44, 45, 46], "Table": [47, 48, 49],
}
PART_COLORS = ["#2563eb", "#f97316", "#16a34a", "#a855f7", "#e11d48", "#06b6d4"]
CORRECT_COLOR = "#cbd5e1"
ERROR_COLOR = "#ef4444"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, key="object_id"):
    result = {}
    for row in rows:
        identity = row.get(key)
        if not identity or identity in result:
            raise ValueError(f"Missing or duplicate {key}: {identity}")
        result[identity] = row
    return result


def part_metrics(truth, prediction, parts):
    """Shape IoU includes all legal parts; double absence contributes one."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.ndim != 1 or truth.shape != prediction.shape or not len(truth):
        raise ValueError("GT and prediction must be non-empty aligned 1D arrays")
    if not np.issubdtype(truth.dtype, np.integer) or not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError("GT and prediction must contain integer labels")
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("Legal part list must be non-empty and unique")
    if not np.isin(truth, parts).all() or not np.isin(prediction, parts).all():
        raise ValueError("GT or prediction contains an illegal part")
    by_part = []
    for part in parts:
        first, second = truth == part, prediction == part
        intersection, union = int((first & second).sum()), int((first | second).sum())
        by_part.append({
            "part": int(part), "intersection": intersection, "union": union,
            "gt_points": int(first.sum()), "pred_points": int(second.sum()),
            "iou": intersection / union if union else 1.0,
        })
    return {
        "accuracy": float((truth == prediction).mean()),
        "shape_iou": float(np.mean([row["iou"] for row in by_part])),
        "error_points": int((truth != prediction).sum()),
        "parts": by_part,
    }


def load_evaluation(directory):
    directory = Path(directory).resolve()
    config = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8-sig"))
    if config.get("status") != "completed":
        raise ValueError(f"Evaluation is not completed: {directory}")
    if config.get("legacy_checkpoint") is not False or config.get("checkpoint", {}).get("selection_split") != "val":
        raise ValueError("Use independent val-selected checkpoints, not legacy test-selected weights")
    checkpoint_hash = config.get("checkpoint", {}).get("sha256")
    if not checkpoint_hash or checkpoint_hash != metrics.get("checkpoint_sha256"):
        raise ValueError("Checkpoint hashes differ between config and metrics")
    manifests = indexed(read_csv(directory / "all_predictions/manifest.csv"))
    shapes = indexed(read_csv(directory / "per_shape.csv"))
    if not manifests or manifests.keys() != shapes.keys():
        raise ValueError("Prediction manifest and per-shape IDs differ")
    sampling = metrics.get("eval_sampling")
    if not sampling or sampling != config.get("eval_sampling"):
        raise ValueError("Sampling metadata differs between config and metrics")
    return {"directory": directory, "config": config, "metrics": metrics,
            "manifest": manifests, "shapes": shapes, "sampling": sampling}


def validate_protocol(first, second):
    if first["sampling"] != second["sampling"]:
        raise ValueError("A/B sampling protocols differ")
    args = [evaluation["config"].get("args", {}) for evaluation in (first, second)]
    if args[0].get("normal") is not False or args[1].get("normal") is not True:
        raise ValueError("Expected --xyz to be XYZ and --normals to include normals")
    if args[0].get("num_votes") != 1 or args[1].get("num_votes") != 1:
        raise ValueError("P4 primary figures require num_votes=1 in both evaluations")
    fingerprints = [evaluation["config"].get("data", {}).get("membership_sha256", {}).get("test")
                    for evaluation in (first, second)]
    if not fingerprints[0] or fingerprints[0] != fingerprints[1]:
        raise ValueError("A/B test split fingerprints differ or are missing")
    if first["manifest"].keys() != second["manifest"].keys():
        raise ValueError("A/B exported object IDs differ")


def load_prediction(evaluation, identity, category):
    entry = evaluation["manifest"][identity]
    row = evaluation["shapes"][identity]
    if entry.get("category") != category or row.get("category") != category:
        raise ValueError(f"Category differs for {identity}")
    directory = evaluation["directory"] / "all_predictions"
    path = (directory / entry["file"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Prediction path escapes all_predictions")
    with np.load(path, allow_pickle=False) as stored:
        if not {"points", "truth", "prediction"}.issubset(stored.files):
            raise ValueError("Prediction NPZ is missing a required array")
        arrays = {key: stored[key].copy() for key in ("points", "truth", "prediction")}
    points, truth = arrays["points"], arrays["truth"]
    if points.ndim != 2 or points.shape != (len(truth), 3) or not np.isfinite(points).all():
        raise ValueError("Points must be finite [N,3] coordinates")
    computed = part_metrics(truth, arrays["prediction"], PARTS[category])
    if int(row["points"]) != len(truth) or int(evaluation["sampling"]["npoints"]) != len(truth):
        raise ValueError("Point count differs from evaluation metadata")
    for computed_key, csv_key in (("accuracy", "accuracy"), ("shape_iou", "iou")):
        if not math.isclose(computed[computed_key], float(row[csv_key]), abs_tol=1e-9, rel_tol=0):
            raise ValueError(f"Prediction does not reproduce recorded {csv_key} for {identity}")
    return arrays, computed, {"path": str(path), "sha256": file_sha256(path)}


def prepare_case(row, first, second):
    identity, category, case_id = row["object_id"], row["category"], row["case_id"]
    if category not in PARTS or not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
        raise ValueError("Unknown category or unsafe case ID")
    if identity not in first["manifest"] or identity not in second["manifest"]:
        raise ValueError(f"Missing frozen case {identity}")
    a, a_metrics, a_source = load_prediction(first, identity, category)
    b, b_metrics, b_source = load_prediction(second, identity, category)
    if not np.array_equal(a["points"], b["points"]) or not np.array_equal(a["truth"], b["truth"]):
        raise ValueError(f"A/B points or GT are not exactly aligned for {identity}")
    correct_a, correct_b = a["prediction"] == a["truth"], b["prediction"] == a["truth"]
    changes = {"wrong_to_right": int((~correct_a & correct_b).sum()),
               "right_to_wrong": int((correct_a & ~correct_b).sum()),
               "both_right": int((correct_a & correct_b).sum()),
               "both_wrong": int((~correct_a & ~correct_b).sum())}
    return {"case_id": case_id, "object_id": identity, "category": category,
            "frozen_selection_role": row.get("selection_role", row.get("role", "specified_id")),
            "selection_basis": row.get("selection_basis", "").strip() or
                               "Frozen diagnostic ID selected from P3 results; not reranked on P4",
            "xyz": a, "normals": b, "xyz_metrics": a_metrics, "normal_metrics": b_metrics,
            "delta_iou_pp": 100 * (b_metrics["shape_iou"] - a_metrics["shape_iou"]),
            "changes": changes, "sources": {"xyz": a_source, "normals": b_source}}


def draw_case(case, path, views=((20, -60), (20, 30)), point_size=4.0, dpi=220, compact=False):
    if len(views) not in (1, 2):
        raise ValueError("Render one or two synchronized views")
    if compact and len(views) != 1:
        raise ValueError("Compact strips require a single view")
    points, truth = case["xyz"]["points"], case["xyz"]["truth"]
    parts = PARTS[case["category"]]
    palette = {part: PART_COLORS[index] for index, part in enumerate(parts)}
    predictions = [case["xyz"]["prediction"], case["normals"]["prediction"]]
    colors = [[palette[int(label)] for label in labels] for labels in (truth, *predictions)]
    colors += [np.where(truth == pred, CORRECT_COLOR, ERROR_COLOR).tolist() for pred in predictions]
    center = (points.min(0) + points.max(0)) / 2
    radius = max(float(np.ptp(points, axis=0).max()) / 2, 0.01) * 1.08
    titles = ["Ground truth",
              f"A: XYZ | IoU {case['xyz_metrics']['shape_iou']:.2%}",
              f"B: XYZ + normals | IoU {case['normal_metrics']['shape_iou']:.2%}",
              f"A errors | {case['xyz_metrics']['error_points']} / {len(points)}",
              f"B errors | {case['normal_metrics']['error_points']} / {len(points)}"]
    if compact:
        titles = ["Ground truth", "A: XYZ", "B: XYZ + normals", "A errors", "B errors"]
    figure_inches = [17, 2.55 if compact else (4.25 if len(views) == 1 else 8.5)]
    fig = plt.figure(figsize=figure_inches, layout="constrained")
    if compact:
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
    for row, (elevation, azimuth) in enumerate(views):
        for column, (title, color) in enumerate(zip(titles, colors)):
            axis = fig.add_subplot(len(views), 5, row * 5 + column + 1, projection="3d")
            axis.set_proj_type("ortho")
            axis.scatter(*points.T, c=color, s=point_size, depthshade=False,
                         linewidths=0, rasterized=True)
            axis.set(xlim=(center[0] - radius, center[0] + radius),
                     ylim=(center[1] - radius, center[1] + radius),
                     zlim=(center[2] - radius, center[2] + radius))
            axis.set_box_aspect((1, 1, 1))
            axis.view_init(elev=elevation, azim=azimuth, vertical_axis="y")
            axis.set_axis_off()
            if row == 0:
                axis.set_title(title, fontsize=11, pad=8)
            if column == 0 and not compact:
                axis.text2D(0, 0.05, f"View {row + 1}: elev {elevation}, azim {azimuth}",
                            transform=axis.transAxes, fontsize=9)
    handles = [Line2D([], [], color=color, marker="o", linestyle="", label=f"Part {part}")
               for part, color in palette.items()]
    handles.extend([Line2D([], [], color=CORRECT_COLOR, marker="o", linestyle="", label="Correct"),
                    Line2D([], [], color=ERROR_COLOR, marker="o", linestyle="", label="Error")])
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               fontsize=9 if compact else 10)
    if not compact:
        fig.suptitle(
            f"{case['case_id']} | {case['category']} | {case['object_id']}\n"
            f"P4 reproduction | {len(points)} identical sampled points | Delta {case['delta_iou_pp']:+.4f} pp\n"
            f"{case['selection_basis']}; scores from the supplied P4 evaluations",
            fontsize=13,
        )
    try:
        fig.savefig(path, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return {"views": [{"elevation": e, "azimuth": a, "vertical_axis": "y"} for e, a in views],
            "projection": "orthographic", "point_size": point_size, "dpi": dpi,
            "figure_inches": figure_inches, "center": center.tolist(), "radius": radius,
            "palette": {str(key): value for key, value in palette.items()},
            "correct_color": CORRECT_COLOR, "error_color": ERROR_COLOR,
            "depthshade": False, "compact": compact,
            "caption_in_image": not compact,
            "caption_requirement": "Identity, selection basis and scores must accompany compact strips in the host document" if compact else None}


def render_cases(xyz, normals, cases, output, dpi=220, point_size=4.0, overwrite=False, single_view=False, compact=False):
    if not 72 <= dpi <= 600 or not 0 < point_size <= 30:
        raise ValueError("Use DPI 72--600 and point size greater than 0 and at most 30")
    if compact and not single_view:
        raise ValueError("Use --single-view with --compact")
    first, second = load_evaluation(xyz), load_evaluation(normals)
    validate_protocol(first, second)
    selected = read_csv(cases)
    if not selected:
        raise ValueError("No cases selected")
    indexed(selected, "case_id")
    indexed(selected, "object_id")
    prepared = [prepare_case(row, first, second) for row in selected]
    output = Path(output).resolve()
    for evaluation in (first, second):
        if output == evaluation["directory"] or output.is_relative_to(evaluation["directory"]):
            raise ValueError("Output cannot modify an input evaluation directory")
    names = [f"{case['case_id']}_{case['category']}_comparison.png" for case in prepared]
    expected = [output / name for name in names] + [output / "render_manifest.json", output / "rendered_cases.csv"]
    if not overwrite and any(path.exists() for path in expected):
        raise FileExistsError("Output artifacts already exist; use another folder or explicit --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    rendered, summaries = [], []
    for case, filename in zip(prepared, names):
        image = output / filename
        views = ((20, -60),) if single_view else ((20, -60), (20, 30))
        parameters = draw_case(case, image, views=views, point_size=point_size, dpi=dpi, compact=compact)
        record = {key: value for key, value in case.items() if key not in ("xyz", "normals")}
        record.update(image=filename, image_sha256=file_sha256(image), drawing=parameters)
        rendered.append(record)
        summaries.append({"case_id": case["case_id"], "object_id": case["object_id"],
                          "category": case["category"], "points": len(case["xyz"]["truth"]),
                          "selection_basis": case["selection_basis"],
                          "frozen_selection_role": case["frozen_selection_role"],
                          "xyz_iou": case["xyz_metrics"]["shape_iou"],
                          "normal_iou": case["normal_metrics"]["shape_iou"],
                          "delta_iou_pp": case["delta_iou_pp"],
                          "xyz_accuracy": case["xyz_metrics"]["accuracy"],
                          "normal_accuracy": case["normal_metrics"]["accuracy"],
                          **case["changes"], "image": filename})
    evaluations = {}
    for name, evaluation in (("xyz", first), ("normals", second)):
        directory = evaluation["directory"]
        evaluations[name] = {
            "directory": str(directory), "run_id": evaluation["metrics"].get("run_id"),
            "checkpoint_sha256": evaluation["metrics"].get("checkpoint_sha256"),
            "sampling": evaluation["sampling"],
            "test_split_sha256": evaluation["config"]["data"]["membership_sha256"]["test"],
            "file_sha256": {name: file_sha256(directory / name) for name in
                            ("config.json", "metrics.json", "per_shape.csv", "all_predictions/manifest.csv")},
        }
    manifest = {"format_version": 1, "renderer_sha256": file_sha256(Path(__file__)),
                "selection_csv": str(Path(cases).resolve()),
                "selection_csv_sha256": file_sha256(cases), "evaluations": evaluations,
                "checks": {"exact_point_and_gt_alignment": True, "legal_labels": True,
                           "per_shape_metrics_recomputed": True, "same_sampling_and_test_split": True},
                "render_environment": {"python": platform.python_version(), "numpy": np.__version__,
                                       "matplotlib": matplotlib.__version__, "device": "cpu"},
                "cases": rendered}
    (output / "render_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "rendered_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, required=True, help="A completed evaluation directory")
    parser.add_argument("--normals", type=Path, required=True, help="B completed evaluation directory")
    parser.add_argument("--cases", type=Path, required=True, help="CSV containing case_id, object_id, category")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--point-size", type=float, default=4.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--single-view", action="store_true", help="render a 4:1 five-panel PNG for slides")
    parser.add_argument("--compact", action="store_true", help="use with --single-view: about 6.67:1 strip; identity and scores belong in the host slide")
    args = parser.parse_args()
    result = render_cases(args.xyz, args.normals, args.cases, args.output,
                          args.dpi, args.point_size, args.overwrite, args.single_view, args.compact)
    print(json.dumps({"cases": len(result["cases"]), "output": str(args.output.resolve()),
                      "checks": result["checks"]}, indent=2))


if __name__ == "__main__":
    main()
