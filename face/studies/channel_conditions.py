"""Post-lock MUCT diagnostic by camera and first/last lighting slot.

One fixed threshold per seed and method is calibrated on the original 25
cross-light pairs. ROC ranks use each subset's own impostors. First/last
positions do not guarantee the same lighting code across different owners.
"""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import balanced_scores, camera_scores, channel_export, image_train, metric_study
from . import channel_transfer as transfer
from .quality_alignment import _unit

REPORT = Path(__file__).resolve().parents[1] / "reports/digiface/transfer"
STRENGTH = 100
CONDITIONS = ("light", "camera", "both")


def scores(x):
    """Rows and columns index owners. Last axis indexes unordered view pairs."""
    eye = np.eye(5, dtype=bool)
    cross = transfer.pairs(x, np.ones_like(eye))
    yield "locked", cross
    yield "light", cross[:, :, eye.ravel()]
    # Select a < b for each slot. The two owner orders give distinct impostors.
    upper = np.triu(~eye, k=1)
    same = [
        transfer.pairs(np.concatenate((side, side), axis=1), upper)
        for side in np.split(x, 2, axis=1)
    ]
    yield "camera", np.concatenate(same, axis=2)
    yield "both", cross[:, :, ~eye.ravel()]


def row(path, **conditions):
    with path.open(encoding="utf-8") as f:
        (result,) = (
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(v) for k, v in conditions.items())
        )
    return result


def verify(expected, values):
    actual = np.array(list(values.values()))
    reference = np.array([float(expected[k]) for k in values])
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-13)
    return np.abs(actual - reference).max()


def replay(runs, seed, method, z, u):
    train, val, test = transfer.split("muct")
    keep, mask, _ = transfer.layout("muct", None)
    model = transfer.fit(z[train][:, :, keep], u[train][:, :, keep], method)
    base = model.residual(z[val, 0][:, keep], u[val, 0][:, keep]) @ model.axes
    calibrated = transfer.pairs(_unit(base * model.scale(STRENGTH)), mask)
    area, cut, strict = transfer.calibrate(calibrated)
    expected = row(REPORT / "muct/points.csv", held="all", seed=seed, method=method)
    checked = {"strength": STRENGTH, "val_log_tar": area, "cut": cut, "strict": strict}
    if method == "channel":
        head, stored = channel_export._head(
            runs / f"quality/channel-models/muct-{seed}.npz"
        )
        for key in ("B", "mu_z", "mu_u", "matrix"):
            fitted = model.matrix(STRENGTH) if key == "matrix" else getattr(model, key)
            np.testing.assert_allclose(fitted, head[key], rtol=0, atol=1e-12)
        np.testing.assert_allclose(cut, stored, rtol=0, atol=1e-13)
    return model.encode(z[test, 0], u[test, 0], STRENGTH), expected, checked


def summarize(draws):
    results, gains, differences = [], [], {}
    for subset in ("locked", *CONDITIONS):
        for method in transfer.PRIMARY:
            stats = transfer.summary(np.mean(draws[subset, method], axis=0))
            if subset == "locked":
                verify(
                    row(REPORT / "muct/scores.csv", group="main", method=method), stats
                )
            results.append({"condition": subset, "method": method, **stats})
        delta = np.asarray(draws[subset, "channel"]) - np.asarray(
            draws[subset, "matched"]
        )
        differences[subset] = delta.mean(0)
        gain = transfer.summary(differences[subset])
        if subset == "locked":
            verify(
                row(REPORT / "muct/effects.csv", group="main", other="matched"), gain
            )
        gains.append(
            {
                "condition": subset,
                "positive_seeds": int((delta[:, 0, 0] > 0).sum()),
                **gain,
            }
        )
    return results, gains, interactions(differences)


def interactions(differences):
    """Three paired differences in channel-minus-matched gains, within each draw."""
    contrasts = {
        (b, a): differences[b] - differences[a] for a, b in combinations(CONDITIONS, 2)
    }
    radius = balanced_scores.radius(np.stack([v[0] for v in contrasts.values()]))
    return [
        {
            "lhs": b,
            "rhs": a,
            **transfer.summary(v),
            "log_tar_sim_low": v[0, 0] - radius,
            "log_tar_sim_high": v[0, 0] + radius,
        }
        for (b, a), v in contrasts.items()
    ]


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    _, val, test = transfer.split("muct")
    weights = camera_scores._draws(len(val), len(test), 2000, 8103, 5)[1]
    draws, points = defaultdict(list), []
    for seed in image_train.SEEDS:
        record = row(REPORT / "layers/audit.csv", panel="muct", seed=seed)
        if (
            image_train.sha(runs / f"quality/layers/muct-{seed}.npz")
            != record["features"]
        ):
            raise ValueError("Unexpected layer cache")
        z, u = transfer.features(runs, "muct", seed)
        for method in transfer.PRIMARY:
            x, expected, checked = replay(runs, seed, method, z, u)
            for subset, matrix in scores(x):
                values = transfer.measure(
                    matrix, weights, checked["cut"], checked["strict"]
                )
                draws[subset, method].append(values)
                genuine = len(test) * matrix.shape[2]
                stats = {
                    **checked,
                    "genuine": genuine,
                    "impostors": genuine * (len(test) - 1),
                    **dict(zip(transfer.MEASURES, values[:, 0], strict=True)),
                }
                error = verify(expected, stats) if subset == "locked" else ""
                points.append(
                    {
                        "seed": seed,
                        "method": method,
                        "condition": subset,
                        **stats,
                        "locked_max_abs_error": error,
                    }
                )
        print(seed, flush=True)
    results, gains, contrasts = summarize(draws)
    out.mkdir(parents=True)
    for name, records in (
        ("points", points),
        ("scores", results),
        ("gains", gains),
        ("contrasts", contrasts),
    ):
        metric_study._save(out / f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
