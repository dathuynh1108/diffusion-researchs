"""Exploratory score ablation on three previously used DigiFace panels.

C is the four-model centroid after orthogonal alignment, R = ||C||. The dot
product of S (unit concatenation) is the mean of the four encoder cosines.
Ck and Sk divide the indicated vector by R**k before taking inner products.
Only graph_C2 applies any learned post-encoder head before alignment.
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from . import balanced_scores, image_train, image_verify, metric_study
from . import quality_alignment as align
from . import quality_fusion as fusion
from . import quality_study as study

GRID = (0, 0.25, 0.5, 1, 2, 4)


def variants(arrays, c, r):
    yield "raw_C1", c / r
    yield "raw_C2", c / r**2
    # C3 and S2 have the same denominator on aligned and mean cosine.
    yield "raw_C3", c / r**3
    stacked = align.mean_scores(arrays)
    yield "raw_S0", stacked
    yield "raw_S1", stacked / r
    yield "raw_S2", stacked / r**2


def additive_tail(c, r, combine, coefficient, length):
    """Keep genuine scores and enough impostors for exact ranks and both cuts."""
    n, v, _ = c.shape
    a, b = np.triu_indices(v, 1)
    agreement = r[..., 0]
    positive = np.empty((n, len(a)))
    scores = np.empty(0)
    owners = np.empty(0, dtype=np.int64)
    unit = c / r
    if not np.allclose(np.linalg.norm(unit, axis=-1), 1, rtol=0, atol=1e-8):
        raise ValueError("Expected finite unit directions")
    # _blocks clips dot products. Keep them at 1/4 scale until after it returns.
    for start, block, genuine in image_verify._blocks(unit / 2):
        stop = start + len(genuine)
        q = agreement[start:stop]
        positive[start:stop] = 4 * genuine + coefficient * (
            1 - combine(q[:, a], q[:, b])
        )
        correction = combine(q.reshape(-1, 1), agreement[start:].reshape(1, -1))
        block *= 4
        block += coefficient * (1 - correction)
        floor = scores.min() if len(scores) == length else -np.inf
        i, j = np.nonzero(block > floor)
        scores = np.concatenate((scores, block[i, j]))
        owners = np.concatenate((owners, (start + i // v) * n + start + j // v))
        if len(scores) > length:
            keep = np.argpartition(scores, -length)[-length:]
            scores, owners = scores[keep], owners[keep]
    order = np.argsort(-scores)
    left, right = np.divmod(owners[order], n)
    return positive.ravel(), scores[order], left, right


def additive(c, r, combine, coefficient, weights, cuts=None):
    """Rank additive scores using the same paired owner weights as study.measure."""
    n, v, _ = c.shape
    total = (n * n - (weights * weights).sum(1)) * v**2 // 2
    budgets = total // 1000
    length = min(total[0], 2 * budgets[0] + 128)
    while True:
        pos, tail, left, right = additive_tail(c, r, combine, coefficient, length)
        ranks = np.searchsorted(-tail, -pos, side="right")
        area = np.empty(len(weights))
        if cuts is None or min(cuts) >= tail[-1] or length == total[0]:
            prefix = np.zeros(length + 1, dtype=np.int64)
            for i, w in enumerate(weights):
                np.cumsum(w[left] * w[right], out=prefix[1:])
                if prefix[-1] <= budgets[i]:
                    break
                credit = -np.log10(np.clip(1000 * prefix[ranks] / total[i], 0.1, 1))
                area[i] = w @ credit.reshape(n, comb(v, 2)).mean(1) / n
            else:
                break
        if length == total[0]:
            raise ArithmeticError("Insufficient impostor mass")
        length = min(2 * length, total[0])
    if cuts is None:
        return area[0], tail[total[0] // np.array([1000, 10000])]
    point = {"log_tar": area[0]}
    for denom, threshold in zip((1000, 10000), cuts, strict=True):
        point[f"threshold_{denom}"] = threshold
        point[f"tar_{denom}"] = (pos > threshold).mean()
        point[f"far_{denom}"] = (tail > threshold).sum() / total[0]
        point[f"roc_{denom}"] = (ranks <= total[0] // denom).mean()
    return point, area


def choose(val, weights, tau):
    """Choose the smallest maximizing minimum-agreement coefficient on val only."""
    rows, selected = [], {}
    for name, combine, grid in (
        ("add_product", np.multiply, (tau,)),
        ("add_min", np.minimum, GRID),
    ):
        for a in grid:
            score, cuts = additive(*val, combine, a, weights[:1])
            rows.append({"method": name, "coefficient": a, "val_log_tar": score})
            if name not in selected or score > selected[name][0]:
                selected[name] = (score, combine, a, cuts)
    for row in rows:
        row["selected"] = int(row["coefficient"] == selected[row["method"]][2])
    return rows, selected


def effects(areas):
    contrasts = {
        f"raw_C2-{name}": areas["raw_C2"] - other
        for name, other in areas.items()
        if name != "raw_C2"
    }
    contrasts["raw_C3-raw_S2"] = areas["raw_C3"] - areas["raw_S2"]
    width = balanced_scores.radius(np.stack(list(contrasts.values())))
    return [study.contrast(k, v, width) for k, v in contrasts.items()]


def run(runs, panel, out):
    if out.exists():
        raise FileExistsError(out)
    xs, ys = zip(
        *(study.panel_data(runs, panel, s) for s in image_train.SEEDS), strict=True
    )
    draws = image_verify._draws(
        len(xs[0]), len(ys[0]), 1000, study.RNG[panel], xs[0].shape[1]
    )
    maps = runs / "quality/maps"
    raw = np.load(maps / "raw.npy", allow_pickle=False)
    val, test = (fusion.consensus(data, raw) for data in (xs, ys))
    rows, areas = [], {}

    def save(name, result):
        point, areas[name] = result
        rows.append({"method": name, **point})
        print(panel, name, point["log_tar"], flush=True)

    for (name, x), (key, y) in zip(
        variants(xs, *val), variants(ys, *test), strict=True
    ):
        if name != key:
            raise ValueError("Mismatched scoring methods")
        save(name, study.measure(x, y, draws, scale=8))
        del x, y
    graph = np.load(maps / "graph.npy", allow_pickle=False)

    def inverse(data):
        c, r = fusion.consensus(fusion._encode(runs, data, "graph"), graph)
        return c / r**2

    save("graph_C2", study.measure(inverse(xs), inverse(ys), draws, scale=8))
    tau = next(r["threshold_1000"] for r in rows if r["method"] == "raw_C1")
    screen, chosen = choose(val, draws[0], tau)
    for name, (_, combine, a, cuts) in chosen.items():
        save(name, additive(*test, combine, a, draws[1], cuts))
    out.mkdir(parents=True)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "screen.csv", screen)
    metric_study._save(out / "effects.csv", effects(areas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=study.RNG, required=True)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
