"""Check the published tables and print the pre-specified sequence of decisions."""

import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).parent
SEEDS = ("42", "43", "44", "45")
EFFECTS = {("A5v2", "A0"): "graph", ("A5v2", "A3"): "kl", ("A3", "A0"): "mass"}
ORDER = ("on_graph", "on_a5_vs_u", "on_kl")
PANELS = ("main", "five", "reserve")


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def matched(x, y):
    if not isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Mismatched estimates {x} and {y}")


def previous(rows, panel):
    old = table(ROOT.parent / "image" / panel / "late" / "contrasts.csv")
    if len(old) != 135:
        raise ValueError("Expected 3 contrasts × 5 summaries × 9 metrics")
    for row in old:
        effect = EFFECTS[row["method"], row["control"]]
        current = rows[f"after_a5_{effect}", row["seed"], row["metric"]]
        for key in ("delta", "ci95_low", "ci95_high", "reps", "bootstrap_seed"):
            matched(row[key], current[key])
        for key in ("positive_seeds", "negative_seeds", "zero_seeds"):
            if row[key] != current[key]:
                raise ValueError("Inconsistent seed counts")


def decisions(panel):
    data = table(ROOT / panel / "contrasts.csv")
    rows = {(r["contrast"], r["seed"], r["metric"]): r for r in data}
    if len(rows) != len(data):
        raise ValueError("Duplicate contrast")
    if panel != "reserve":
        previous(rows, panel)
    for row in data:
        if row["seed"] != "mean":
            continue
        name, metric = row["contrast"], row["metric"]
        points = [float(rows[name, s, metric]["delta"]) for s in SEEDS]
        matched(sum(points) / len(SEEDS), row["delta"])
        if name.startswith("interaction_"):
            suffix = name.removeprefix("interaction_")
            for seed in (*SEEDS, "mean"):
                a = float(rows[f"after_a5_{suffix}", seed, metric]["delta"])
                b = float(rows[f"on_{suffix}", seed, metric]["delta"])
                matched(a - b, rows[name, seed, metric]["delta"])
    active = True
    for name in ORDER:
        effect = rows[name, "mean", "tar_1000"]
        delta = float(effect["delta"])
        lo, hi = float(effect["ci95_low"]), float(effect["ci95_high"])
        roc = float(rows[name, "mean", "roc_1000"]["delta"])
        positive = int(effect["positive_seeds"])
        passed = (
            (delta >= 0.003 or isclose(delta, 0.003, abs_tol=1e-14, rel_tol=0))
            and lo > 0
            and positive >= 3
            and roc > 0
        )
        status = ("pass" if passed else "stop") if active else "descriptive"
        print(
            panel,
            name,
            status,
            f"{100 * delta:+.4f} [{100 * lo:+.4f}, {100 * hi:+.4f}]",
            f"ROC {100 * roc:+.4f}",
            f"{positive}/4",
        )
        active = active and passed


def check_probes():
    probes = {(r["arm"], r["seed"], r["group"]): r for r in table(ROOT / "novelty.csv")}
    for row in table(ROOT / "swap.csv"):
        if row["cell"] not in ("seen", "photo"):
            continue
        reference = probes[row["arm"], row["seed"], row["cell"]]
        for k, key in (("kl4", "kl4"), ("m4", "m4"), ("median_kl4", "kl_median")):
            matched(row[k], reference[key])
    for row in table(ROOT / "history.csv"):
        if row["epoch"] == "77":
            reference = probes["A5v2", row["seed"], row["group"]]
            for key in reference.keys() & row.keys() - {"group"}:
                matched(reference[key], row[key])


if __name__ == "__main__":
    check_probes()
    for name in PANELS:
        decisions(name)
