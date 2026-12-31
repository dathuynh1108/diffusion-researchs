"""Summaries from public counts. Each assignment reuses the same CFP identities."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .benchmark import write


def aggregate(rows):
    index = {}
    for r in rows:
        key = tuple(
            r[k] for k in ("encoder", "coverage", "denom", "rule", "method", "trial")
        )
        if key in index:
            raise ValueError(key)
        index[key] = int(r["tp"]), int(r["fa"])
    groups = defaultdict(list)
    for (enc, coverage, denom, rule, method, trial), (tp, fa) in index.items():
        p, n = index[enc, coverage, denom, rule, "cosine", trial]
        groups[enc, coverage, denom, rule, method].append((tp - p, fa - n))
    for (enc, coverage, denom, rule, method), group in groups.items():
        if len(group) != 10:
            raise ValueError("Missing reassignment")
        tp, fa = zip(*group, strict=True)
        yield {
            "encoder": enc,
            "coverage": coverage,
            "denom": denom,
            "rule": rule,
            "method": method,
            "mean_tp_delta": mean(tp),
            "min_tp_delta": min(tp),
            "max_tp_delta": max(tp),
            "mean_fa_delta": mean(fa),
            "min_fa_delta": min(fa),
            "max_fa_delta": max(fa),
            "positive": sum(p > 0 for p in tp),
            "ties": tp.count(0),
            "positive_without_extra_fa": sum(p > 0 and n <= 0 for p, n in group),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    with (args.root / "resplit.csv").open() as file:
        write(args.root / "summary.csv", list(aggregate(csv.DictReader(file))))
