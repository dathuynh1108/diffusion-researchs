"""CFP coverage intervention on identical pairs. No labels enter the graph."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load, unit
from .gallery_graph import scores


def roster(z, outside, mask):
    n, _, d = z.shape
    if outside.shape != z.shape or mask.shape != (n,) or mask.dtype != bool:
        raise ValueError("Expected aligned within-split blocks and a boolean mask")
    refs = np.where(mask[:, None, None], z[:, 4:10], outside[:, 4:10])
    f, p = z[:, :4], z[:, 10:14]
    endpoints = np.concatenate([p.reshape(-1, d), f.reshape(-1, d)])
    raw = scores(endpoints, refs.reshape(-1, d))
    second = raw.pop("second")
    width = len(endpoints) // 2

    def grid(matrix):
        # Probe owner × probe slot × enrollment owner × enrollment slot.
        return matrix.reshape(n, 4, n, 4).transpose(1, 3, 0, 2)

    table = {k: grid(a[:width, width:]) for k, a in raw.items()}
    limit = np.minimum.outer(second[:width], second[width:])
    # Only this separate upper-information reference uses ownership.
    enrolled = unit(f + mask[:, None, None] * refs.sum(axis=1, keepdims=True))
    return {
        **table,
        "gate": grid(limit),
        "cosine": grid(endpoints[:width] @ endpoints[width:].T),
        "labeled": grid(endpoints[:width] @ enrolled.reshape(-1, d).T),
    }, second


def matched(z, gate, base):
    """Keep direct decisions outside the gate and use at most its FA inside."""
    candidates = gate & ~np.eye(z.shape[-1], dtype=bool)
    budget = int((base & candidates).sum())
    negatives = z[candidates]
    if not len(negatives):
        # Unidentifiable operating point. Preserve the direct decisions.
        return base.copy(), None
    if budget == len(negatives):
        return np.where(gate, True, base), None
    t = float(np.partition(negatives, -budget - 1)[-budget - 1])
    return np.where(gate, z > t, base), t


def count_difference(a, b):
    changed = a ^ b
    pos = int(np.trace(changed, axis1=-2, axis2=-1).sum())
    return pos, int(changed.sum()) - pos


def run(panel):
    rows, changes = [], []
    for name, data in panel.items():
        cal, donors, test, others = np.split(data.z[:472], 4)
        n = len(cal)
        half = np.arange(n) < n // 2
        full = np.ones(n, dtype=bool)
        _, external = roster(cal, donors, ~full)
        limit = float(np.sort(external)[-(len(external) // 100) - 1])
        calibration, _ = roster(cal, donors, full)
        settings = {"full": full, "half": half, "complement": ~half, "external": ~full}
        contexts = {k: roster(test, others, mask)[0] for k, mask in settings.items()}
        for denom in (1000, 10000):
            cuts = {k: cutoff(z, denom) for k, z in calibration.items() if k != "gate"}
            first = {}
            for case, table in contexts.items():
                gate = table["gate"] > limit
                pos = int(np.trace(gate, axis1=-2, axis2=-1).sum())
                for rule in ("transfer", "roc"):
                    base_cut = (
                        cuts["cosine"]
                        if rule == "transfer"
                        else cutoff(table["cosine"], denom)
                    )
                    base = table["cosine"] > base_cut
                    for method, z in table.items():
                        if method == "gate":
                            continue
                        for routed in (
                            [False]
                            if method in ("cosine", "labeled")
                            else [False, True]
                        ):
                            if rule == "transfer":
                                threshold = cuts[method]
                                a = z > threshold
                                if routed:
                                    a = np.where(gate, a, base)
                            elif routed:
                                a, threshold = matched(z, gate, base)
                            else:
                                threshold = cutoff(z, denom)
                                a = z > threshold
                            meta = {
                                "encoder": name,
                                "denom": denom,
                                "method": method,
                                "routed": routed,
                            }
                            rows.append(
                                dict(
                                    **meta,
                                    coverage=case,
                                    rule=rule,
                                    gate_cut=limit,
                                    gate_pos=pos,
                                    gate_neg=int(gate.sum()) - pos,
                                    threshold=threshold,
                                    **rates(a, np.diagonal(base, axis1=-2, axis2=-1)),
                                )
                            )
                            if rule == "transfer":
                                key = (method, routed)
                                if case == "full":
                                    first[key] = a
                                elif case == "external":
                                    p, m = count_difference(a, first[key])
                                    changes.append(
                                        dict(
                                            **meta,
                                            genuine_disagreements=p,
                                            impostor_disagreements=m,
                                            genuine_min_error=p / (2 * 16 * n),
                                            impostor_min_error=m
                                            / (2 * 16 * n * (n - 1)),
                                        )
                                    )
    return rows, changes


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summary, flips = run(load(args.cache))
    write(args.output / "rates.csv", summary)
    write(args.output / "context.csv", flips)
