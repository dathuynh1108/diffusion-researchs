"""Run the locked pilot and release only aggregate evidence."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .cfp import load, scores


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def cutoff(z, denominator):
    if not np.isfinite(z).all() or z.shape[-1] != z.shape[-2]:
        raise ValueError("Need finite square verification scores")
    neg = z[..., ~np.eye(z.shape[-1], dtype=bool)].ravel()
    k = len(neg) // denominator
    return float(np.partition(neg, -k - 1)[-k - 1])


def rates(accepted, ref):
    hit = np.diagonal(accepted, axis1=-2, axis2=-1)
    n = hit.size
    good = int(hit.sum())
    fa = int(accepted.sum()) - good
    m = accepted.size - n
    return {
        "genuine": n,
        "impostors": m,
        "tp": good,
        "fa": fa,
        "tar": good / n,
        "far": fa / m,
        "fixed": int((hit & ~ref).sum()),
        "lost": int((~hit & ref).sum()),
    }


def boundary(cal, threshold):
    s = cal["S"]
    bonus = cal["F"] - s
    band = abs(s - threshold) <= 0.01
    v = []
    for ispos in (True, False):
        select = band & (np.eye(s.shape[-1], dtype=bool) == ispos)
        v.append(
            (int(select.sum()), float(bonus[select].mean()) if select.any() else None)
        )
    return {
        "genuine": v[0][0],
        "impostors": v[1][0],
        "d2_genuine": v[0][1],
        "d2_impostor": v[1][1],
    }


def evaluate(panel):
    points, bands, risk = [], [], []
    for model, all_data in panel.items():
        for role in ("profile", "frontal"):
            cal, c0 = scores(all_data[:100], all_data[100:304], role)
            test, c = scores(all_data[:100], all_data[304:], role)
            groups = np.searchsorted(np.quantile(c0, [0.2, 0.4, 0.6, 0.8]), c)
            for denom in (10000, 1000):
                meta = {"encoder": model, "probe": role, "denom": denom}
                bands.append({**meta, **boundary(cal, cutoff(cal["S"], denom))})
                for rule, source in (("transfer", cal), ("roc", test)):
                    ref = np.diagonal(test["M"], axis1=-2, axis2=-1) > cutoff(
                        source["M"], denom
                    )
                    for method, z in test.items():
                        t = cutoff(source[method], denom)
                        a = z > t
                        item = dict(**meta, rule=rule, method=method)
                        points.append({**item, "threshold": t, **rates(a, ref)})
                        if denom != 10000:
                            continue
                        for k in range(5):
                            cols = groups == k
                            tp = int(
                                (
                                    np.diagonal(a, axis1=-2, axis2=-1)
                                    & cols[:, None, :]
                                ).sum()
                            )
                            fa = int((a & cols[:, None, None, :]).sum()) - tp
                            n = int(cols.sum()) * a.shape[1]
                            risk.append(
                                dict(
                                    **item,
                                    group=k + 1,
                                    genuine=n,
                                    impostors=n * (a.shape[-1] - 1),
                                    tp=tp,
                                    fa=fa,
                                )
                            )
    return points, bands, risk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    tables = evaluate(load(args.cache))
    for name, rows in zip(("scores", "bands", "risk"), tables, strict=True):
        write(args.output / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
