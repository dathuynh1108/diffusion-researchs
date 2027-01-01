"""Reload exported heads. Check aggregate counts and pair the same owners across seeds."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load
from .compact_eval import contrasts, evaluate, scores
from .compact_head import CompactHead


def replay(rows, panels, heads, repeats):
    samples = {}
    for r in rows:
        name = r["encoder"]
        initial, arm, seed = r["initial"], r["loss"], r["seed"]
        model = CompactHead.load(heads / f"{name}_{initial}_{arm}_{seed}.npz")
        cal, _, check = np.split(panels[name].z, 3)
        z = model.encode(check)
        np.testing.assert_allclose(
            z[0, 0], model.encode(check[0, 0]), rtol=0, atol=1e-6
        )
        stats, draws = evaluate(scores(model.encode(cal)), scores(z), reps=repeats)
        for k, v in stats.items():
            if not np.isclose(float(r[k]), v, rtol=0, atol=1e-9):
                raise ValueError(
                    f"Replay mismatch for {name}/{initial}/{arm}/{seed}/{k}"
                )
        key = f"{initial}_{arm}"
        dest = samples.setdefault(name, {}).setdefault(key, {})
        if seed in dest:
            raise ValueError("Duplicate seed")
        dest[seed] = draws
    for name, methods in samples.items():
        avg = {}
        for key, seeds in methods.items():
            if set(seeds) != {"42", "43", "44"}:
                raise ValueError("Expected seeds 42 through 44")
            avg[key] = {
                metric: np.mean([d[metric] for d in seeds.values()], axis=0)
                for metric in seeds["42"]
            }
        for key in avg:
            for ref in ("two_move_A5v2", "two_move_A0"):
                if key == ref or (ref == "two_move_A0" and key != "two_A0"):
                    continue
                yield dict(
                    encoder=name, lhs=ref, rhs=key, **contrasts(avg, (ref,), (key,))
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("cfp", "out", "heads"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    with (args.out / "finetune.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    write(
        args.out / "finetune_contrasts.csv",
        list(replay(rows, load(args.cfp), args.heads, 2000)),
    )
