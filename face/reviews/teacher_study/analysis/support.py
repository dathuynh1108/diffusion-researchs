"""Separate endpoint support from a two-endpoint veto. See SUPPORT_PLAN.md."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from face.studies.connectivity import TEMPERATURE, K

from .benchmark import cutoff, rates, write
from .cfp import load, unit


def prepare(z, donors, mask):
    d = z.shape[-1]
    q = np.concatenate([z[:, 10:14], z[:, :4]], axis=1).transpose(1, 0, 2)
    r = np.where(mask[:, None, None], z[:, 4:10], donors[:, 4:10]).reshape(-1, d)
    sim = q @ r.T
    top = np.argsort(-sim, axis=-1, kind="stable")[..., :K]
    weight = np.exp(np.take_along_axis(sim, top, axis=-1) / TEMPERATURE)
    centers = unit(np.einsum("ijk,ijkd->ijd", weight, r[top]))
    return (
        q,
        centers,
        r[top[..., 0]],
        np.take_along_axis(sim, top[..., 1:2], axis=-1)[..., 0],
    )


def measures(prepared, threshold):
    x, mu, one, second = prepared
    flag = second > threshold

    def score(p, f):
        return p[:, None] @ f[None].swapaxes(-2, -1)

    def scale(z):
        return score(z[:4], z[4:])

    def route(v):
        return np.where(flag[..., None], v, x)

    side = flag[:4, None, :, None].astype(int) + 2 * flag[None, 4:, None, :]
    merge = unit(x + mu)
    new = route(merge)
    direct = scale(x)
    everywhere = scale(merge)
    return {
        "cosine": direct,
        "independent": scale(new),
        "both": np.where(side == 3, everywhere, direct),
        "always": everywhere,
        "only_f": score(x[:4], new[4:]),
        "only_p": score(new[:4], x[4:]),
        "replace": scale(route(mu)),
        "top1": scale(route(unit(x + one))),
    }, side


def run(panel):
    rows, parts = [], []
    for name, data in panel.items():
        cal, donors, test, outsiders = np.split(data.z[:472], 4)
        full = np.ones(len(cal), dtype=bool)
        half = np.arange(len(cal)) < len(cal) // 2
        settings = {"full": full, "half": half, "complement": ~half, "external": ~full}
        ext = prepare(cal, donors, ~full)[-1].ravel()
        limit = np.sort(ext)[-(len(ext) // 100) - 1]
        cal_scores = [
            measures(prepare(cal, donors, m), limit)[0] for m in settings.values()
        ]
        for coverage, mask in settings.items():
            scores, side = measures(prepare(test, outsiders, mask), limit)
            for denom in (1000, 10000):
                for rule in ("transfer", "worst_cal", "roc"):
                    for method, z in scores.items():
                        if rule == "transfer":
                            t = cutoff(cal_scores[0][method], denom)
                        elif rule == "roc":
                            t = cutoff(z, denom)
                        else:
                            t = max(cutoff(c[method], denom) for c in cal_scores)
                        a = z > t
                        if method == "cosine":
                            direct = a
                            ref = np.diagonal(a, axis1=-2, axis2=-1)
                        meta = {
                            "encoder": name,
                            "coverage": coverage,
                            "rule": rule,
                            "method": method,
                            "denom": denom,
                        }
                        rows.append(dict(**meta, threshold=t, **rates(a, ref)))
                        if method == "independent":
                            for code, label in enumerate(("neither", "p", "f", "both")):
                                for pos in (True, False):
                                    cells = (side == code) & (
                                        np.eye(len(test), dtype=bool) == pos
                                    )
                                    parts.append(
                                        dict(
                                            **meta,
                                            side=label,
                                            genuine=pos,
                                            n=int(cells.sum()),
                                            before=int(direct[cells].sum()),
                                            after=int(a[cells].sum()),
                                            gained=int((a & ~direct & cells).sum()),
                                            lost=int((direct & ~a & cells).sum()),
                                        )
                                    )
    return rows, parts


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summary, parts = run(load(args.cache))
    write(args.output / "support.csv", summary)
    write(args.output / "sides.csv", parts)
