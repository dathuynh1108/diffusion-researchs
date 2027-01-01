"""Recompute the decisions from published aggregates. No biometric data needed."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
SEEDS = ("42", "43", "44", "45")
PANELS = ("main", "five", "reserve")


def read(key):
    with (ROOT / key).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def match(a, b):
    if not isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Inconsistent totals {a} and {b}")


def panel_decision(name):
    rows = read(f"{name}/metrics.csv")
    stats = {(r["metric"], r["seed"]): r for r in rows}
    pairs = read(f"{name}/pairs.csv")
    if len(stats) != len(rows) or len(pairs) != 32:
        raise ValueError("Duplicated or missing data")
    for row in rows:
        if row["seed"] == "mean":
            match(
                row["value"],
                mean(float(stats[row["metric"], s]["value"]) for s in SEEDS),
            )
    for row in pairs:
        seed = row["seed"]
        fixed, lost = int(row["fixed"]), int(row["lost"])
        match(fixed - lost, int(row["control_rejections"]) - int(row["a5_rejections"]))
        key = f"{row['grouping']}_vs_{row['control']}_"
        match(
            stats[key + row["group"], seed]["value"], (fixed - lost) / int(row["pairs"])
        )
        match(
            stats[key + "interaction", seed]["value"],
            float(stats[key + "high", seed]["value"])
            - float(stats[key + "rest", seed]["value"]),
        )
    for seed in SEEDS:
        for control in ("A3", "A0"):
            for group in ("residual", "raw"):
                subset = [
                    r
                    for r in pairs
                    if r["seed"] == seed
                    and r["control"] == control
                    and r["grouping"] == group
                ]
                if sorted(r["group"] for r in subset) != ["high", "rest"]:
                    raise ValueError("Missing strata")
                match(
                    sum(int(r["pairs"]) for r in subset),
                    44640 if name == "main" else 20000,
                )

    def effect(key, field="value"):
        return float(stats[key, "mean"][field])

    auc = "auc_full_minus_base"
    high = "residual_vs_A3_high"
    predicts = (
        effect(auc) >= 0.01
        and effect(auc, "ci95_low") > 0
        and effect("brier_full_minus_base") < 0
    )
    helps = (
        effect(high) >= 0.003
        and effect(high, "ci95_low") > 0
        and effect("residual_vs_A3_interaction", "ci95_low") > 0
    )
    print(
        name,
        "incremental AUC",
        round(effect(auc), 6),
        "conditional TAR gain (pp)",
        round(100 * effect(high), 5),
    )
    return predicts, helps


def retention():
    novelty = {
        (r["seed"], r["arm"], r["group"]): r for r in read("../activation/novelty.csv")
    }
    replication = {
        (r["seed"], r["arm"]): r
        for r in read("../activation/single.csv")
        if r["cell"] == "none"
    }
    rows = read("retention.csv")
    passes = []
    for group in ("1", "2"):
        for arm in ("A0", "A5v2"):
            part = [r for r in rows if r["cohort"] == group and r["arm"] == arm]
            if sorted(r["seed"] for r in part) != list(SEEDS):
                raise ValueError("Expected four seeds")
            for r in part:
                for prefix, field in (("", "gap"), ("flat_", "flat_gap")):
                    match(
                        r[field],
                        float(r["photo_" + prefix + "kl4"])
                        - float(r["seen_" + prefix + "kl4"]),
                    )
                for key in ("seen", "photo"):
                    if float(r[key + "_max_abs_flat_stay"]) > 1e-12:
                        raise ValueError("Nonzero stay-only divergence")
                    if group == "1":
                        base = novelty[r["seed"], arm, key]
                        for metric in ("kl4", "m4"):
                            match(base[metric], r[key + "_" + metric])
                        match(base["kl_median"], r[key + "_median_kl4"])
                if group == "2":
                    match(replication[r["seed"], arm]["kl4"], r["seen_kl4"])
            share = sum(float(r["flat_gap"]) for r in part) / sum(
                float(r["gap"]) for r in part
            )
            fewest = min(int(r["reduced_batches"]) for r in part)
            print(
                "cohort",
                group,
                arm,
                "remaining gap",
                round(share, 5),
                "min batches",
                fewest,
            )
            passes.append(share < 0.5 and fewest > 9)
    return all(passes)


if __name__ == "__main__":
    outcomes = [panel_decision(p) for p in PANELS]
    for label, values in zip(
        ("prediction", "sampling"), zip(*outcomes, strict=True), strict=True
    ):
        print(label, values[0] and any(values[1:]))
    print("retention sensitivity", retention())
