"""Fourth panel. Validate the locked distribution of errors after score rescaling."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from . import (
    image_train,
    image_verify,
    metric_study,
    quality_loss,
    quality_study,
)
from . import quality_fusion as fusion


def _masses(w, high, views):
    """Three rows for all pairs, pairs touching a low image, and the rest."""
    h = w @ high
    total = w.sum(1)
    genuine = total * comb(views, 2)
    other_g = w @ (high * (high - 1) // 2)
    impostor = (total**2 - (w * w).sum(1)) * views**2 // 2
    other_i = (h**2 - (w * w) @ (high**2)) // 2
    return np.stack((genuine, genuine - other_g, other_g)), np.stack(
        (impostor, impostor - other_i, other_i)
    )


def _accepted(x, low, cut, w):
    """Weighted counts above the transferred cutoff without truncating ties."""
    n, v, _ = x.shape
    flags = low.ravel()
    g = quality_loss._positives(x)
    same = g.value > cut
    other = ~(flags[g.left] | flags[g.right])
    gp = w @ np.stack(
        [
            np.count_nonzero(m.reshape(n, -1), 1)
            for m in (same, same & ~other, same & other)
        ],
        axis=1,
    )
    fp = np.zeros((3, len(w)), dtype=np.int64)
    for start, b, _ in image_verify._blocks(x):
        a, j = np.nonzero(b > cut)
        a += start * v
        j += start * v
        for k in range(0, len(a), 1024):
            left, right = a[k : k + 1024], j[k : k + 1024]
            touched = flags[left] | flags[right]
            weights = w[:, left // v] * w[:, right // v]
            fp[0] += weights.sum(1)
            fp[1] += weights @ touched.astype(np.int64)
    fp[2] = fp[0] - fp[1]
    return gp.T, fp


def groups(x, low, threshold, w):
    if not np.isfinite(x).all() or np.max(np.linalg.norm(x, axis=2)) >= 8:
        raise ValueError("Invalid score range")
    g, i = _masses(w, (~low).sum(1), x.shape[1])
    if min(g.min(), i.min()) <= 0:
        raise ValueError("Empty stratum in a bootstrap draw")
    tp, fa = _accepted(x / 8, low, threshold / 64, w)
    return {
        "genuine": g,
        "impostors": i,
        "tp": tp,
        "fa": fa,
        "tar": tp / g,
        "fmr": fa / i,
    }


def _variants(runs, arrays, maps):
    z = fusion._encode(runs, arrays, "graph")
    c, r = fusion.consensus(z, maps)
    return r[..., 0], {
        "graph_mean": fusion.align.mean_scores(z),
        "graph": c / r,
        "inverse": c / r**2,
    }


def _effects(scores):
    base, new = scores["graph"], scores["inverse"]
    for name in base:
        diff = new[name] - base[name]
        if name == "fmr_gap":
            diff = -diff
        lo, hi = np.quantile(diff[1:], [0.025, 0.975])
        yield {
            "metric": name,
            "delta": diff[0],
            "lo": lo,
            "hi": hi,
            "lower_family": np.quantile(diff[1:], 0.05 / 3),
        }


def run(runs, out):
    xs, ys = zip(
        *(
            quality_study.panel_data(runs, "confirm", seed)
            for seed in image_train.SEEDS
        ),
        strict=True,
    )
    maps = np.load(runs / "quality" / "maps" / "graph.npy", allow_pickle=False)
    r0, cal = _variants(runs, xs, maps)
    r, test = _variants(runs, ys, maps)
    floor = np.quantile(r0, 0.1)
    low = r < floor
    draws = image_verify._draws(len(r0), len(r), 1000, 7861, 5)
    scores = {}
    rows = []
    for name, x in test.items():
        point, area = quality_study.measure(cal[name], x, draws, scale=8)
        for d in (1000, 10000):
            threshold = point[f"threshold_{d}"]
            rates = groups(x, low, threshold, draws[1])
            np.testing.assert_allclose(
                [rates["tar"][0, 0], rates["fmr"][0, 0]],
                [point[f"tar_{d}"], point[f"far_{d}"]],
                rtol=0,
                atol=1e-14,
            )
            if d == 1000:
                scores[name] = {
                    "log_tar": area,
                    "low_tar": rates["tar"][1],
                    "fmr_gap": np.abs(rates["fmr"][1] - rates["fmr"][2]),
                }
            for i, label in enumerate(("all", "low", "other")):
                rows.append(
                    dict(
                        method=name,
                        denominator=d,
                        stratum=label,
                        threshold=threshold,
                        cal_q10=floor,
                        low_images=low.sum(),
                        log_tar=area[0] if i == 0 else "",
                        **{k: v[i, 0] for k, v in rates.items()},
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "rates.csv", rows)
    metric_study._save(out / "effects.csv", list(_effects(scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
