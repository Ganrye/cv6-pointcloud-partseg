"""Recalculate the P2 tables from the saved scores. No inference or file writes."""

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = ("XYZ", "normal", "invT")
N_POINTS = 2048


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


def verify_training(summary):
    log = rows("training.csv")
    assert len(log) == 600
    for model in MODELS:
        history = [r for r in log if r["model"] == model]
        assert [int(r["epoch"]) for r in history] == list(range(1, 201))
        best = max(history, key=lambda r: float(r["val_instance_miou"]))
        ref = summary["validation"][model]
        assert int(best["epoch"]) == ref["epoch"]
        check(float(best["val_instance_miou"]), ref["miou"])
        if model == "invT":
            assert all(int(r["fallback_objects_train_and_val"]) == 0 for r in history)


def verify_diagnostic(summary, test_ids):
    val = json.loads((ROOT / "diagnostics/validation.json").read_text(encoding="utf-8"))
    assert val["sha256"] == summary["validation"]["normal"]["sha256"]
    assert val["source_epoch"] + 1 == summary["validation"]["normal"]["epoch"]
    objects = rows("diagnostics/objects.csv")
    ids = {r["object"] for r in objects}
    assert len(ids) == len(objects) == 1867 and ids.isdisjoint(test_ids)
    for mode, result in val["metrics"].items():
        check(np.mean([float(r[mode + "_iou"]) for r in objects]), result["instance_miou"])
        for k in ("changed", "fixed", "harmed"):
            assert sum(int(r[mode + "_" + k]) for r in objects) == result[k]
    for row in rows("diagnostics/categories.csv"):
        scores = [float(r[row["mode"] + "_iou"]) for r in objects if r["category"] == row["category"]]
        assert len(scores) == int(row["count"])
        check(np.mean(scores), float(row["iou"]))


def main():
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    verify_training(summary)
    objects = rows("objects.csv")
    ids = {r["object_id"]: i for i, r in enumerate(objects)}
    n = len(objects)
    assert len(ids) == n == 2874
    verify_diagnostic(summary, ids)

    # The paired test recorded wrong-to-right and right-to-wrong counts.
    fixed, harmed = np.array([[int(r["fixed"]), int(r["harmed"])] for r in objects]).T
    assert (fixed.sum(), harmed.sum()) == (summary["fixed"], summary["harmed"])
    xyz, normal = np.array([[float(r["XYZ_accuracy"]), float(r["normal_accuracy"])]
                            for r in objects]).T
    acc = np.column_stack((xyz, normal, normal + (fixed - harmed) / N_POINTS))
    check(acc * N_POINTS, np.rint(acc * N_POINTS))
    iou = np.array([[float(r[m + "_iou"]) for m in MODELS] for r in objects])
    assert np.all((0 <= iou) & (iou <= 1)) and np.all((0 <= acc) & (acc <= 1))
    delta = 100 * np.diff(iou, axis=1)
    check(delta[:, 1], [float(r["delta_pp"]) for r in objects])

    # Keep all small parts from the same object together in each resample.
    parts = rows("small_parts.csv")
    assert len(parts) == len({(r["object_id"], r["part"]) for r in parts}) == 681
    small = np.zeros((n, 2))
    part_iou = np.array([[float(r["original"]), float(r["invT"])] for r in parts])
    for r, (a, b) in zip(parts, part_iou):
        i = ids[r["object_id"]]
        assert r["category"] == objects[i]["category"] and 1 <= int(r["points"]) <= 102
        small[i] += [100 * (b - a), 1]

    # Preserve the archived category and within-category order for this RNG stream.
    cats = rows("contributions.csv")
    assert len(cats) == 16 and {r["category"] for r in cats} == {r["category"] for r in objects}
    rng = np.random.default_rng(42)
    draws = np.zeros((3000, 6))
    means = []
    for row in cats:
        idx = [i for i, r in enumerate(objects) if r["category"] == row["category"]]
        size = len(idx)
        assert size == int(row["n"])
        means.append(iou[idx].mean(axis=0))
        check(100 * means[-1], [float(row[m + "_pct"]) for m in MODELS])
        check(delta[idx].mean(axis=0), [float(row["normal_minus_XYZ_pp"]), float(row["invT_minus_normal_pp"])])
        check(delta[idx, 1].sum() / n, float(row["contribution_to_instance_pp"]))
        check(delta[idx, 1].mean() / len(cats), float(row["contribution_to_class_pp"]))
        # Two Instance and two Class contrasts, then small-part sum and count.
        weights = np.column_stack((delta[idx] / n, delta[idx] / (size * len(cats)), small[idx]))
        for start in range(0, len(draws), 100):
            picks = rng.choice(size, size=(100, size), replace=True)
            draws[start:start + 100] += weights[picks].sum(axis=1)

    scores = np.column_stack((acc.mean(axis=0), np.mean(means, axis=0), iou.mean(axis=0)))
    small_means = part_iou.mean(axis=0)
    print("model   epoch    val_inst     test_acc    class_mIoU   inst_mIoU    small_IoU")
    for j, model in enumerate(MODELS):
        val = summary["validation"][model]
        ref = summary["metrics"][model]
        check(scores[j], [ref[k] for k in ("accuracy", "class_miou", "instance_miou")])
        assert ref["objects"] == n and ref["points"] == n * N_POINTS
        if j:
            check(small_means[j - 1], ref["small_iou"])
            assert ref["small_instances"] == len(parts)
        values = [val["miou"], *scores[j]]
        print(f"{model:7} {val['epoch']:5}", *(f"{x:11.4%}" for x in values),
              f"{small_means[j-1]:11.4%}" if j else "          -")

    diffs = 100 * np.r_[np.diff(scores[:, 2]), np.diff(scores[:, 1]), np.diff(small_means)]
    assert (draws[:, 5] > 0).all()
    draws[:, 4] /= draws[:, 5]
    bounds = np.quantile(draws[:, :5], [0.025, 0.975], axis=0)
    check(bounds[:, 1], summary["inst_ci_pp"])
    check([100 * (scores[2, 0] - scores[1, 0]), diffs[3], diffs[1], diffs[4]],
          [summary["delta_pp"][k] for k in ("accuracy", "class_miou", "instance_miou", "small_iou")])
    intervals = rows("paired_intervals.csv")
    assert len(intervals) == len(diffs)
    for k, row in enumerate(intervals):
        lo, hi = bounds[:, k]
        check([diffs[k], lo, hi], [float(row[f]) for f in ("delta_pp", "low95_pp", "high95_pp")])
        print(f"{row['contrast']:15} {row['metric']:14} {diffs[k]:+.4f} pp [{lo:+.4f}, {hi:+.4f}]")
    print("OK: training, validation diagnostic, paired test scores and bootstrap intervals")


if __name__ == "__main__":
    main()
