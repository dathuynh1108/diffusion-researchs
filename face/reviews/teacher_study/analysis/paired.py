"""Paired deltas vs each score, using public operating counts only."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .benchmark import write


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["trial"], row["encoder"], row["denom"], row["coverage"]
        groups[key].append(row)
    summaries = defaultdict(list)
    for (_, enc, d, case), group in groups.items():
        (target,) = [r for r in group if r["method"] == "cross_second"]
        for r in group:
            if r["method"] == "cross_second":
                continue
            delta = {k: int(target[k]) - int(r[k]) for k in ("tp", "fa", "fa_cov1")}
            item = {
                **delta,
                "tp_at_fa": int(target["tp"]) - int(r["tp_at_fa"]),
                "fa_at_tp": int(target["fa"]) - int(r["fa_at_tp"]),
            }
            for name in (
                [case, "pooled_halves"] if case in ("half", "complement") else [case]
            ):
                summaries[enc, d, name, r["method"]].append(item)
    for (enc, d, case, method), items in summaries.items():
        if len(items) != (20 if case == "pooled_halves" else 10):
            raise ValueError("Incomplete pairs")
        summary = {
            "encoder": enc,
            "denom": d,
            "coverage": case,
            "baseline": method,
            "n": len(items),
        }
        for k in items[0]:
            vals = [r[k] for r in items]
            summary.update(
                {
                    k + "_mean": mean(vals),
                    k + "_min": min(vals),
                    k + "_max": max(vals),
                    k + "_better": sum(
                        v > 0 if k.startswith("tp") else v < 0 for v in vals
                    ),
                    k + "_tie": vals.count(0),
                }
            )
        yield {
            **summary,
            "tp_up_no_extra_fa": sum(r["tp"] > 0 and r["fa"] <= 0 for r in items),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    with (args.root / "rethreshold.csv").open() as f:
        write(args.root / "paired.csv", list(aggregate(csv.DictReader(f))))
