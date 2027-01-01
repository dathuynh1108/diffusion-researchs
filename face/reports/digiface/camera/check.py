"""Recompute published effects and validate independent enumerations without images."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT / path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(x, y):
    if not isclose(float(x), float(y), abs_tol=1e-12, rel_tol=0):
        raise ValueError(f"{x} != {y}")


def mix(a, b, p):
    return (1 - p) * a + p * b


def synthetic(name, audit, expected):
    points = rows(f"{name}/points.csv")
    keys = {(r["seed"], r["method"], r["split"]): r for r in points}
    cross_check = rows(f"{name}/{audit}.csv")
    if len(keys) != len(points) or len(cross_check) != expected:
        raise ValueError("Unexpected row count")
    for row in cross_check:
        result = keys[row["seed"], row["method"], row["split"]]
        for field in (
            "threshold",
            "fmr",
            "tar_same",
            "tar_cross",
            "log_same",
            "log_cross",
        ):
            check(result[field], row[field])
    for point in points:
        for metric in ("log", "tar"):
            a, b = (float(point[f"{metric}_{s}"]) for s in ("same", "cross"))
            check(mix(a, b, 6 / 7), point[metric + "_all"])

    endpoints = {}
    for row in rows(f"{name}/contrasts.csv"):
        split, metric, arm, group = (
            row[k] for k in ("split", "metric", "right", "stratum")
        )

        def values(method, s, split=split, metric=metric):
            return [
                float(keys[str(seed), method, split][f"{metric}_{s}"])
                for seed in range(42, 46)
            ]

        def delta(s, arm=arm):
            return [
                a - b for a, b in zip(values("graph", s), values(arm, s), strict=True)
            ]

        diff = (
            [a - b for a, b in zip(delta("cross"), delta("same"), strict=True)]
            if group == "interaction"
            else delta(group)
        )
        check(mean(diff), row["delta"])
        check(sum(x > 0 for x in diff), row["positive"])
        if arm == "wccn" and metric == "log":
            endpoints[split, group] = mean(diff)
    for row in rows(f"{name}/decisions.csv"):
        p = float(row["p"])
        for split in ("val", "test"):
            d = mix(endpoints[split, "same"], endpoints[split, "cross"], p)
            check(d, row[split + "_delta"])
        selected = "graph" if float(row["val_delta"]) > 0 else "wccn"
        if selected != row["select"]:
            raise ValueError("Validation choice changed")
        d = float(row["test_delta"])
        check(max(0, -d if selected == "graph" else d), row["loss"])
    print(name, "independent rows", expected, "verified")


def camera(name):
    points = rows(f"{name}/points.csv")
    for row in points:
        check(float(row["tp"]) / int(row["genuine"]), row["tar"])
        check(float(row["fa"]) / int(row["impostors"]), row["fmr"])
    for row in rows(f"{name}/contrasts.csv"):

        def value(method, group, metric=row["metric"]):
            return mean(
                float(x[metric])
                for x in points
                if x["method"] == method and x["stratum"] == group
            )

        def effect(group, right=row["right"]):
            return value("graph", group) - value(right, group)

        group = row["stratum"]
        observed = (
            effect("cross") - effect("same")
            if group == "cross_minus_same"
            else effect(group)
        )
        check(observed, row["delta"])
    print(name, "counts and contrasts verified")


def main():
    synthetic("part4", "balanced_audit", 16)
    synthetic("part5", "neighbor_audit", 24)
    validation = rows("part5/validation.csv")
    scores = {
        k: mean(float(r["log_tar"]) for r in validation if int(r["k"]) == k)
        for k in (1, 3, 7, 15, 31)
    }
    best = max(scores, key=scores.get)
    for r in validation:
        check(r["selected"], int(int(r["k"]) == best))
    camera("a0")
    camera("mobile")
    replay = [
        {k: v for k, v in r.items() if k != "draws"}
        for r in rows("a0/precision.csv")
        if r["draws"] == "2000"
    ]
    if replay != [r for r in rows("a0/contrasts.csv") if r["right"] == "wccn"]:
        raise ValueError("Bootstrap prefix mismatch")
    print("Selected k", best, "and 2,000-draw replay verified")


if __name__ == "__main__":
    main()
