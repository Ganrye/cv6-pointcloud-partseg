"""Audit archived P2 results without model weights, point clouds, or third-party packages."""

import base64
import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2] / "results"
BASE = ROOT / "p2_sampling45"
TABLES = BASE / "tables"
NS = (512, 1024, 2048)
SEEDS = range(42, 47)
MODELS = ("xyz", "normal", "invT")
METRICS = ("instance_miou", "class_miou", "accuracy", "small_iou")
EXTRA = METRICS + ("matched_small_iou",)


def read(name):
    with (TABLES / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return int(r["n"]), int(r["seed"]), r["model"]


def check(a, b, where):
    if not isclose(float(a), float(b), abs_tol=1e-9, rel_tol=0):
        raise ValueError(f"{where}: {a} != {b}")


def stats(row, vals, prefix=""):
    for label, op in [("mean", mean), ("sd", stdev), ("minimum", min), ("maximum", max)]:
        check(
            row[prefix + label], op(vals), (row.get("comparison", row.get("model")), prefix + label)
        )


def validate_objects(runs):
    # Each object occurs once per sampling configuration, with all three model scores.
    grouped = defaultdict(list)
    with gzip.open(TABLES / "objects.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        cohorts = defaultdict(dict)
        for r in csv.DictReader(f):
            n, s = int(r["n"]), int(r["seed"])
            cohort = cohorts[n, s]
            assert r["object_id"] not in cohort
            cohort[r["object_id"]] = r["category"]
            for m in MODELS:
                grouped[n, s, m, r["category"]].append(float(r[m]))
    assert set(cohorts) == set(product(NS, SEEDS))
    assert all(len(ids) == 2874 and ids == cohorts[2048, 42] for ids in cohorts.values())
    cats = read("categories")
    assert len(cats) == len(grouped) == 720
    by_group = defaultdict(list)
    for r in cats:
        ix = key(r)
        vals = grouped.pop((*ix, r["category"]))
        assert len(vals) == int(r["count"])
        check(mean(vals), r["iou_pct"], ix)
        by_group[ix].append(vals)
    for ix, row in runs.items():
        vals = by_group[ix]
        assert len(vals) == 16
        check(mean(mean(g) for g in vals), row["class_miou"], ix)
        check(mean(x for g in vals for x in g), row["instance_miou"], ix)


def verify_support():
    # Numeric cells are stored in percentage points in the submitted workbook.
    with ZipFile(next(BASE.glob("*.xlsx"))) as wb:
        assert wb.testzip() is None
        columns = [
            ("summary9", {"C": "instance_miou_mean", "D": "instance_miou_sd"}),
            ("paired", {"D": "mean", "F": "wins"}),
            ("runs45", {"E": "instance_miou", "H": "small_iou"}),
            ("density", {"C": "mean"}),
            ("categories", {"F": "iou_pct"}),
            ("common_points", {"E": "instance_miou", "H": "small_iou"}),
        ]
        for j, (table, fields) in enumerate(columns, 1):
            sheet = ElementTree.fromstring(wb.read(f"xl/worksheets/sheet{j}.xml"))
            cells = {c.attrib["r"]: c.findtext("{*}v") for c in sheet.findall(".//{*}c")}
            for i, row in enumerate(read(table), 5):
                for col, name in fields.items():
                    check(cells[col + str(i)], row[name], (table, i, name))
    html = next(BASE.glob("*.html")).read_text(encoding="utf8")
    for name in ["01_density", "02_paired", "03_fixed_points"]:
        assert base64.b64encode((BASE / "figures" / (name + ".png")).read_bytes()).decode() in html


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable consistency checks.")
    original = json.loads(
        (ROOT / "p2_normal_alignment" / "summary.json").read_text(encoding="utf8")
    )
    protocol = json.loads((BASE / "protocol.json").read_text(encoding="utf8"))
    assert protocol["training_seed"] == 42
    data, common = read("runs45"), read("common_points")
    runs = {key(r): r for r in data}
    fixed = {key(r): r for r in common}
    assert len(data) == len(common) == 45 and set(runs) == set(fixed) == set(
        product(NS, SEEDS, MODELS)
    )
    audit = read("sampling")
    assert len(audit) == len({r["input_hash"] for r in audit}) == 15
    assert {(int(r["n"]), int(r["seed"])) for r in audit} == set(product(NS, SEEDS))
    for ix, r in runs.items():
        n, s, m = ix
        assert int(r["objects"]) == 2874 and int(r["small_upper"]) == n // 20
        assert int(fixed[ix]["fixed_points"]) == 512
        assert fixed[ix]["small_count"] == runs[512, s, m]["small_count"]
        if n == 512:
            for k in METRICS:
                check(r[k], fixed[ix][k], ix)
    for m in MODELS:
        label = "XYZ" if m == "xyz" else m
        for k in ("sha256", "epoch"):
            assert original["validation"][label][k] == protocol["weights"][m][k]
        for field in METRICS:
            if field in original["metrics"][label]:
                check(
                    runs[2048, 42, m][field],
                    100 * original["metrics"][label][field],
                    (label, field),
                )
    validate_objects(runs)
    nine = read("summary9")
    assert len(nine) == 9 and {(int(r["n"]), r["model"]) for r in nine} == set(product(NS, MODELS))
    for row in nine:
        for k in EXTRA:
            stats(row, [float(runs[int(row["n"]), s, row["model"]][k]) for s in SEEDS], k + "_")
    for table, count in [("paired", 45), ("density", 15)]:
        rows = read(table)
        assert len(rows) == count
        seen = set()
        for r in rows:
            k = r["metric"]
            if table == "paired":
                a, b = r["comparison"].split("-")
                n = t = int(r["n"])
            else:
                assert r["comparison"] == "2048-512"
                a = b = r["model"]
                n, t = 2048, 512
            seen.add((n, t, a, b, k))
            vals = [float(runs[n, s, a][k]) - float(runs[t, s, b][k]) for s in SEEDS]
            stats(r, vals)
            for s, v in zip(SEEDS, vals):
                check(r[f"seed_{s}"], v, (n, k, s))
            if table == "paired":
                check(r["wins"], sum(v > 0 for v in vals), (a, b, k))
                if (a, b) == ("normal", "xyz") and k in METRICS:
                    assert min(vals) > 0
                if (a, b) == ("invT", "normal"):
                    if k == "instance_miou":
                        assert min(vals) > 0
                    if k == "class_miou":
                        assert max(vals) < 0
        assert len(seen) == count
    for m in MODELS:

        def deltas(source, k):
            return [float(source[2048, s, m][k]) - float(source[512, s, m][k]) for s in SEEDS]

        full = deltas(runs, "instance_miou")
        same = deltas(fixed, "instance_miou")
        assert max(full) < 0 and min(same) > 0
        print(
            f"{m:6} 2048-512, instance pp: all {mean(full):+.3f}, fixed {mean(same):+.3f}, fixed small {mean(deltas(fixed, 'small_iou')):+.3f}"
        )
    verify_support()
    print(
        "OK: 45 runs, 43110 object records, 720 category records, paired differences, workbook and figures."
    )


if __name__ == "__main__":
    main()
