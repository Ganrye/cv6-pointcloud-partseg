"""Lock one single-backbone and one two-backbone configuration using tune alone."""
import argparse
import csv
from statistics import mean, stdev
import json
import numpy as np
import torch
from experiment import (BASE, CUTS, Evaluation, Gate, HERE, OUT, SEEDS, Split,
                        original, read, scores, setup, sha)

KEYS = ("instance", "category", "small")
REPEATED = ["silu", "gelu", "continue", "labels", "context", "context_labels",
            "ssg", "ssg_context_labels"]
PILOTS = ["weighted", "wide", "wide_labels", "glu", "glu_labels"]


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def average(rows):
    return {k: mean(r[k] for r in rows) for k in KEYS}


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def lock():
    ref = read(OUT / "base.json")[CUTS.index(.2)]
    table = []
    for kind in ["base", "blend"] + PILOTS + REPEATED:
        names = [kind] if kind in ("base", "blend") else [
            f"{kind}_{s}" for s in (SEEDS if kind in REPEATED else [493])]
        curves = [read(OUT / (name + ".json")) for name in names]
        assert all([r["cut"] for r in curve] == CUTS for curve in curves)
        for j, cut in enumerate(CUTS):
            rows = [c[j] for c in curves]
            avg = average(rows)
            eligible = (avg["category"] >= ref["category"] - .20 and avg["small"] >= ref["small"] - .50)
            table.append(dict(kind=kind, runs=len(rows), cut=cut, **avg, eligible=eligible,
                              instance_sd=stdev(r["instance"] for r in rows) if len(rows)>1 else "",
                              **{f"seed_{s}": r["instance"] for s, r in zip(SEEDS, rows)}))
    write_csv("tune.csv", table)
    choices = {}
    for track, dual in [("single", False), ("dual", True)]:
        pool = [r for r in table if r["eligible"] and r["runs"] == 3 and ("ssg" in r["kind"]) == dual]
        best = max(pool, key=lambda r:r["instance"])
        kind = best["kind"]
        choices[track] = dict(kind=kind, cut=best["cut"], tune=best,
                              weights={str(s): sha(OUT / f"{kind}_{s}.pt") for s in SEEDS})
    save("lock.json", dict(original=sha(BASE / "mlp.pt"), protocol=sha(BASE / "protocol.json"), choices=choices))
    print(choices)


def ci(values, category):
    rng = np.random.default_rng(31126)
    sums = np.zeros(3000)
    for c in np.unique(category):
        x = values[category == c]
        sums += rng.choice(x, size=(3000, len(x)), replace=True).sum(1)
    return np.percentile(sums / len(values), [2.5, 97.5]).tolist()


def load_gate(kind, seed, width):
    model = Gate(width, kind)
    model.load_state_dict(torch.load(OUT / f"{kind}_{seed}.pt", weights_only=True, map_location="cpu"))
    return model.cuda().eval()


def changes(ev, old, new):
    diff = old != new
    was = np.where(old, ev.ok_b, ev.ok_a)
    now = np.where(new, ev.ok_b, ev.ok_a)
    return dict(changed=int(diff.sum()), fixed=int((~was & now).sum()), harmed=int((was & ~now).sum()))


def review():
    setup()
    plan = read(HERE / "lock.json")
    assert plan["original"] == sha(BASE / "mlp.pt") and plan["protocol"] == sha(BASE / "protocol.json")
    val = Split("val")
    proto = read(BASE / "protocol.json")
    ref_score = scores(original().cuda(), val.inputs("base"))[0]
    tests = {"original": [ref_score > .20]}
    for kind in ["silu"] + [p["kind"] for p in plan["choices"].values()]:
        choice = next((v for v in plan["choices"].values() if v["kind"] == kind), None)
        x = val.inputs(kind)
        masks = []
        for seed in SEEDS:
            if choice:
                assert sha(OUT / f"{kind}_{seed}.pt") == choice["weights"][str(seed)]
            score = scores(load_gate(kind, seed, x.size(1)), x)[0]
            masks.append(score > (choice["cut"] if choice else .20))
        tests[kind] = masks
    assert np.array_equal(tests["original"][0], tests["silu"][0])
    report, rows, by_cat = {}, [], []
    for split in ("tune", "review", "all"):
        ids = proto[split] if split != "all" else np.arange(val.n)
        ev = Evaluation(val, ids)
        ref = tests["original"][0][ev.mask]
        base, base_iou = ev.result(ref)
        expected = read(BASE / "gate_validation.json")["groups"][split]["selected"]
        assert all(abs(base[k] - expected[k]) < 1e-7 for k in KEYS)
        report[split] = {}
        for name, masks in tests.items():
            metrics, ious = [], []
            for s, mask in zip(SEEDS, masks):
                selected = mask[ev.mask]
                m, obj = ev.result(selected)
                metrics.append(m)
                ious.append(obj)
                rows.append(dict(split=split, kind=name, seed=s, **m, **changes(ev, ref, selected)))
            avg = average(metrics)
            delta = np.mean(ious, axis=0) - base_iou
            report[split][name] = dict(**avg, delta={k:avg[k]-base[k] for k in KEYS},
                                       instance_ci=ci(delta, ev.c))
            if split == "review":
                for c, cat in enumerate(val.meta["categories"]):
                    by_cat.append(dict(kind=name, category=cat, n=int(ev.counts[c]),
                                       delta_pp=float(delta[ev.c == c].mean())))
                print(name, report[split][name])
    write_csv("results.csv", rows)
    write_csv("review_categories.csv", by_cat)
    save("summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "review"))
    args = parser.parse_args()
    (lock if args.stage == "lock" else review)()
