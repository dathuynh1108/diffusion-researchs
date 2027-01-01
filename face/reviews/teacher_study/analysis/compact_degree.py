"""Hold images and people fixed while varying the number of reachable views."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load
from .compact_eval import contrasts
from .compact_sensitivity import measure
from .compact_teacher import moments


def blocks(z, size):
    """Eight fixed images per person, alternating frontal/profile in each block."""
    if size not in (2, 4, 8):
        raise ValueError("Expected blocks of 2, 4 or 8 images")
    x = np.stack((z[:, :4], z[:, 10:14]), axis=2)
    return x.reshape(-1, size, z.shape[-1])


def within_source(panel, encoder):
    support, check = panel[:316], panel[316:]
    for size in (2, 4, 8):
        fit = moments([blocks(support, size)])
        scale = np.eye(len(fit.total))
        names = ("two", "two_move", "uniform", "mix", "mix_move")
        values = {name: measure(fit.graphs[name], scale, check, 2000) for name in names}
        for row in fit.returns:
            graph = row["method"]
            lhs = graph + "_move"
            for rhs in (graph, "uniform"):
                yield dict(
                    encoder=encoder,
                    shots=size,
                    owners=len(support),
                    images=8 * len(support),
                    mean_return=row["mean_return"],
                    lhs=lhs,
                    rhs=rhs,
                    left=values[lhs]["log_tar"][0],
                    right=values[rhs]["log_tar"][0],
                    **contrasts(values, (lhs,), (rhs,)),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for name, panel in load(args.cfp).items():
        rows.extend(within_source(panel.z, name))
    write(args.out / "degree.csv", rows)
