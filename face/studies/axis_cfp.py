"""Replay fixed two-view axis scores on the original CFP single-probe draws."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .local_cfp import DENOMINATORS, decisions, roster, summarize
from .pose_data import features, load
from .pose_templates import arcs, unit
from .score import require


def matrices(q, a, b):
    """The same fixed coefficients apply to both encoders and both probe roles."""
    mean = q @ unit(a + b).T
    axis = (q @ unit(a - b).T) ** 2
    c = (a * b).sum(1)
    return {
        "mean": mean,
        "mean_axis": mean + axis,
        "mean_c": mean - 0.1 * c,
        "full": mean + axis - 0.1 * c,
        "best": np.maximum(q @ a.T, q @ b.T),
        "arc": arcs(q, a, b),
    }


def compare(scores, first, denominator):
    results = {k: decisions(x, first, denominator) for k, x in scores.items()}
    for name, baseline in [*((k, "mean") for k in scores), ("full", "mean_c")]:
        full, cross, counts = results[name]
        reference = results[baseline]
        row = {
            "method": name if baseline == "mean" else "full_vs_mean_c",
            "target_far": 1 / denominator,
            **counts,
        }
        for key, accepted, prior in (
            ("roc", full, reference[0]),
            ("cross", cross, reference[1]),
        ):
            row[key + "_ta"] = int(accepted.sum())
            row[key + "_fixed"] = int((accepted & ~prior).sum())
            row[key + "_lost"] = int((~accepted & prior).sum())
        yield row


def run(output):
    if any((output / name).exists() for name in ("summary.csv", "draws.csv")):
        raise FileExistsError(output)
    info, _, _, groups = load()
    first = sum(map(len, groups[:5]))
    require(first == 215 and sum(map(len, groups)) == 447, "Changed CFP split")
    models = {k: unit(features(k, info).astype(np.float64)) for k in ("MBF", "A0_frozen")}
    rows = []
    for draw in range(1, 21):
        probes, refs, _, _ = roster(groups, draw)
        for name, z in models.items():
            for i, probe in enumerate(("frontal", "profile")):
                scores = matrices(z[probes[:, i]], z[refs[:, 0]], z[refs[:, 1]])
                for target in DENOMINATORS:
                    rows.extend(
                        {"draw": draw, "model": name, "probe": probe, **row}
                        for row in compare(scores, first, target)
                    )
    summary = list(summarize(rows))
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "draws.csv", rows)
    _write(output / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/local/axis_cfp"))
    run(**vars(parser.parse_args()))
