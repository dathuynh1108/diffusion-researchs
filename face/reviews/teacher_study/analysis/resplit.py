"""Post-hoc sensitivity to assignment of the same 474 identities."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import cross, gallery
from .benchmark import write
from .cfp import load


def run(panel):
    rng = np.random.default_rng(18071)
    for trial in range(10):
        idx = rng.permutation(474)
        perm = {k: v[idx] for k, v in panel.items()}
        for source, table in [
            ("cross", cross.run(perm)),
            ("gallery", gallery.run(perm)[0]),
        ]:
            for r in table:
                if source == "gallery" and not r["routed"]:
                    continue
                if r["rule"] == "worst_cal":
                    continue
                yield {
                    "trial": trial,
                    "source": source,
                    **{
                        k: r[k]
                        for k in (
                            "encoder",
                            "coverage",
                            "rule",
                            "denom",
                            "method",
                            "threshold",
                            "genuine",
                            "impostors",
                            "tp",
                            "fa",
                            "fixed",
                            "lost",
                        )
                    },
                }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "resplit.csv", list(run(load(args.cache))))
