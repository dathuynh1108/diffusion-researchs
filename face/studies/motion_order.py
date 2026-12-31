"""Secondary task. Given two images, which has the larger horizontal offset?"""

import argparse
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .motion_study import SPLITS
from .motion_templates import donors, extremes, load, templates, unit
from .score import require


def unused(x, idx):
    """Independent reference images for picking a plausible but incorrect donor."""
    mask = np.ones(x.shape[:-1], dtype=bool)
    np.put_along_axis(mask, idx, False, axis=2)
    require(np.all(mask.sum(axis=2) == 6), "Expected two distinct endpoints per half")
    return unit(unit(x[mask].astype(float)).reshape(*x.shape[:2], 6, -1).sum(axis=2))


def nearest_wrong(ref):
    sim = ref[:, 1] @ ref[:, 0].T
    np.fill_diagonal(sim, -np.inf)
    return sim.argmax(axis=1)


def kernel(m, d, n, e, degree=1):
    # Implicit features [d, m tensor d]. Reversing a pair negates the entire feature.
    return (d @ e.T) * (1 + m @ n.T) ** degree


def learn_order(fit, degree=1):
    """Fit only on ordered contrasts. Their reversals have identical squared error."""
    m = np.vstack(fit.center)
    d = np.vstack(fit.direction)
    k = kernel(m, d, m, d, degree)
    alpha = np.linalg.solve(k + np.eye(len(k)), np.ones(len(k)))

    def predict(center, change):
        return kernel(center, change, m, d, degree) @ alpha

    return predict


def compare(fit, t, ref, predict):
    a, b = t.direction[:, 0], t.direction[:, 1]
    own = (a * b).sum(1)
    matched = donors(t.covariates()[:, 0])
    return {
        "own": own,
        "nearest_other": (a[nearest_wrong(ref)] * b).sum(1),
        "matched_other": (a[matched] * b).sum(1),
        "population": b @ unit(fit.direction.mean(axis=(0, 1))),
        "shared": predict(t.center[:, 1], b),
    }


def correct(values):
    # For random presentation order, both orientations yield the same hit or miss.
    return (values > 0).astype(float) + 0.5 * (values == 0)


def combine(cal, test):
    grid = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    weight = max(grid, key=lambda w: correct(cal["shared"] + w * cal["own"]).sum())
    return weight, test["shared"] + weight * test["own"]


def paired(a, b):
    delta = correct(a) - correct(b)
    draws = np.random.default_rng(571).integers(len(a), size=(2000, len(a)))
    low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return {
        "gains": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "delta": delta.mean(),
        "low": low,
        "high": high,
    }


def groups(geom):
    pos = geom[..., 1]
    conf = geom[..., 0]
    both = (pos[:, :, 0] <= -0.05) & (pos[:, :, 1] >= 0.05)
    strong = (pos[:, :, 0] <= -0.2) & (pos[:, :, 1] >= 0.2)
    yield "all", np.ones(len(geom), dtype=bool)
    yield "both_sides", both.all(1)
    yield "wide", strong.all(1)
    yield "opposite_confidence", np.prod(conf[:, :, 1] - conf[:, :, 0], axis=1) < 0
    yield "opposite_magnitude", np.prod(abs(pos[:, :, 1]) - abs(pos[:, :, 0]), axis=1) < 0


def order_scores(x, geom, replica=None):
    keep, idx = extremes(geom)
    f, s = SPLITS["fit"], SPLITS["cal"]
    fit = templates(x[f], geom[f], idx[f], keep[f])
    cal = templates(x[s], geom[s], idx[s], keep[s])
    predict = learn_order(fit)
    c = compare(fit, cal, unused(x[s][keep[s]], idx[s][keep[s]]), predict)
    if replica is None:
        t = SPLITS["test"]
        tx, tg = x[t], geom[t]
    else:
        tx, tg = replica
    valid, ids = extremes(tg)
    test = templates(tx, tg, ids, valid)
    r = compare(fit, test, unused(tx[valid], ids[valid]), predict)
    w, r["combined"] = combine(c, r)
    # A swap in B must reverse every decision without using the B endpoints' pose metadata.
    reverse = predict(test.center[:, 1], -test.direction[:, 1])
    require(np.allclose(reverse, -r["shared"]), "Order leak in shared model")
    if replica is not None:
        all_fit = templates(x, geom, idx, keep)
        for degree in (1, 2):
            r[f"shared_2000_degree{degree}"] = learn_order(all_fit, degree)(
                test.center[:, 1], test.direction[:, 1]
            )
        r["reversed"] = -r["own"]
    return r, w, cal, test


def summarize(name, r, w, test):
    for group, mask in groups(test.geometry):
        if not mask.any():
            continue
        for method, v in r.items():
            interval = (
                paired(v[mask], r["shared"][mask])
                if method in ("combined", "own", "population")
                else dict.fromkeys(["gains", "losses", "delta", "low", "high"])
            )
            yield {
                "model": name,
                "group": group,
                "method": method,
                "weight": w if method == "combined" else None,
                "labels": int(mask.sum()),
                "hits": correct(v[mask]).sum(),
                "rate": correct(v[mask]).mean(),
                **interval,
            }


def study(name, x, geom):
    scores, weight, _, test = order_scores(x, geom)
    return summarize(name, scores, weight, test)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/face-motion-v1/order.csv"))
    args = p.parse_args()
    _, geom, encoders = load()
    _write(args.output, [r for name, x in encoders.items() for r in study(name, x, geom)])
