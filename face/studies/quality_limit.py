"""Evaluate an upper limit on the angular correction using a calibration quantile."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    balanced_study,
    image_train,
    image_verify,
    metric_study,
    quality_mirror,
    quality_mirror_study,
    quality_study,
)

LEVELS = {"cosine": None, "angular": 0, "quartile": 0.25, "median": 0.5}
GROUPS = ("neither", "one_low", "both_low")


def panel_data(runs, seed, panel):
    if panel == "mirror":
        return quality_mirror_study._data(runs, seed)
    src = runs / "quality/part5-flip"
    with (src / "audit.csv").open() as f:
        (row,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
    original, work = runs / "graph_full", runs / "multiview"
    z = balanced_study._panel(original, work, seed, "part5")
    flipped = src / f"seed-{seed}-flip.npz"
    for key, path in (
        ("flipped", flipped),
        ("vectors", work / "part5" / f"seed-{seed}.npz"),
        ("checkpoint", original / "results" / f"seed-{seed}/A0/final.pt"),
    ):
        if image_train.sha(path) != row[key]:
            raise ValueError("Part 5 digest mismatch")
    return tuple(zip(z, metric_study._load(flipped, (1000, 1000, 8)), strict=True))


def _numbers(h, l):
    return np.stack([h * (h - 1) // 2, h * l, l * (l - 1) // 2])


def strata(z, low, cut, w):
    """Resample owners. Repeated draws of the same owner cannot form impostors."""
    _n, v, _ = z.shape
    flags = low.astype(np.int64)
    count = flags.sum(1)
    h = v - count
    g = _numbers(h, count) @ w.T
    left, right = w @ h, w @ count
    same = w * w
    imp = np.stack(
        (
            (left**2 - same @ (h * h)) // 2,
            left * right - same @ (h * count),
            (right**2 - same @ (count**2)) // 2,
        )
    )
    if np.any(imp <= 0) or np.any(g <= 0):
        raise ValueError("Empty stratum")
    a, b = np.triu_indices(v, 1)
    tp, fa = np.zeros_like(g), np.zeros_like(imp)
    for start, block, positive in image_verify._blocks(z):
        stop = start + len(positive)
        group = flags[start:stop, a] + flags[start:stop, b]
        for k in range(3):
            tp[k] += w[:, start:stop] @ np.count_nonzero(
                (positive > cut) & (group == k), axis=1
            )
        i, j = np.nonzero(block > cut)
        i += start * v
        j += start * v
        kind = flags.ravel()[i] + flags.ravel()[j]
        for k in range(3):
            left, right = i[kind == k] // v, j[kind == k] // v
            for idx in range(0, len(left), 512):
                part = slice(idx, idx + 512)
                fa[k] += (w[:, left[part]] * w[:, right[part]]).sum(1)
    return g, imp, tp, fa


def screen(runs, out):
    """Exploratory grid on the two earlier validation sets, before Part 5."""
    rows = []
    for seed in (42, 43):
        u = quality_mirror.axis(runs, seed)
        for panel in ("five_val", "balanced_val"):
            with np.load(
                runs / f"quality/flip/{panel}-{seed}.npz", allow_pickle=False
            ) as src:
                d, r = quality_mirror.geometry(src["raw"], src["flip"])
            low = r[..., 0] < np.quantile(r, 0.1)
            w = np.ones((1, len(d)), dtype=int)
            for q in (None, 0, 0.1, 0.25, 0.5, 0.75, 1):
                z = (
                    d
                    if q is None
                    else quality_mirror.lift(
                        d, 0.5 * np.maximum(r, np.quantile(r, q)) ** 2, u
                    )
                )
                cuts = image_verify._measure(z, w)
                area = image_verify._measure(z, w, cuts)["log_tar"][0]
                for denom, cut in zip((1000, 10000), cuts[0], strict=True):
                    g, i, tp, fa = strata(z, low, cut, w)
                    rows.append(
                        {
                            "seed": seed,
                            "panel": panel,
                            "quantile": q,
                            "log_tar": area,
                            "denominator": denom,
                            "both_low_tar": tp[-1, 0] / g[-1, 0],
                            "both_low_fmr": fa[-1, 0] / i[-1, 0],
                        }
                    )
    out.mkdir(parents=True)
    metric_study._save(out / "scores.csv", rows)


def run(runs, panel, out):
    if panel == "screen":
        return screen(runs, out)

    rows = []
    data = defaultdict(list)
    for seed in image_train.SEEDS:
        val, test = panel_data(runs, seed, panel)
        u = quality_mirror.axis(runs, seed)
        a, r0 = quality_mirror.geometry(*val)
        b, r = quality_mirror.geometry(*test)
        rng = 7863 if panel == "mirror" else 7847
        draws = image_verify._draws(len(a), len(b), 1000, rng, a.shape[1])
        q10 = np.quantile(r0, 0.1)
        low = r[..., 0] < q10
        for name, level in LEVELS.items():
            x, y = a, b
            floor = 0
            if level is not None:
                if level:
                    floor = float(np.quantile(r0, level))
                x = quality_mirror.lift(a, 0.5 * np.maximum(r0, floor) ** 2, u)
                y = quality_mirror.lift(b, 0.5 * np.maximum(r, floor) ** 2, u)
            point, area = quality_study.measure(x, y, draws)
            g, i, tp, fa = strata(
                image_verify._panel(y, y.shape[1]),
                low,
                point["threshold_1000"],
                draws[1],
            )
            np.testing.assert_allclose(
                [tp[:, 0].sum() / g[:, 0].sum(), fa[:, 0].sum() / i[:, 0].sum()],
                [point["tar_1000"], point["far_1000"]],
                rtol=0,
                atol=1e-14,
            )
            row = {"seed": seed, "method": name, "q10": q10, "floor": floor, **point}
            data[name, "area"].append(area)
            for k, group in enumerate(GROUPS):
                rates = {"tar": tp[k] / g[k], "fmr": fa[k] / i[k]}
                for key, values in rates.items():
                    data[name, group + "_" + key].append(values)
                    row[group + "_" + key] = values[0]
                for key, values in (
                    ("genuine", g),
                    ("impostors", i),
                    ("tp", tp),
                    ("fa", fa),
                ):
                    row[group + "_" + key] = values[k, 0]
            rows.append(row)
            print(panel, seed, name, area[0], row["both_low_fmr"], flush=True)
    means = {key: np.mean(values, 0) for key, values in data.items()}
    effects = [
        quality_study.contrast(name + "_" + metric, values)
        for (name, metric), values in means.items()
    ]
    for method in ("angular", "quartile", "median"):
        delta = means[method, "area"] - means["cosine", "area"]
        effects.append(quality_study.contrast(method + "-cosine", delta))
        if method != "angular":
            reduced = means["angular", "both_low_fmr"] - means[method, "both_low_fmr"]
            effects.append(
                quality_study.contrast("both_low_fmr_angular-" + method, reduced)
            )
    out.mkdir(parents=True, exist_ok=False)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--panel", choices=("mirror", "part5", "screen"), required=True)
    run(**vars(parser.parse_args()))
