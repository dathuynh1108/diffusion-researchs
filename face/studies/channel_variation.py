"""Post hoc trace decomposition for fixed channel heads on held-out owners."""

import argparse
from pathlib import Path

import numpy as np

from . import channel_export, channel_transfer, image_train, metric_study
from .quality_alignment import _unit


def _energy(x):
    """Mean squared length, averaging all axes except features."""
    return np.square(x).sum(-1).mean()


def _effects(x):
    """Orthogonal camera, endpoint and interaction terms on a centered 2x5 grid."""
    grid = x.reshape(-1, 2, 5, x.shape[-1])
    camera = grid.mean(1, keepdims=True)
    endpoint = grid.mean(2, keepdims=True)
    return {
        "camera": _energy(camera),
        "endpoint": _energy(endpoint),
        "camera_endpoint": _energy(grid - camera - endpoint),
    }


def traces(x, panel):
    """Finite-panel decomposition. Within and between share the same denominator."""
    x = np.asarray(x, dtype=np.float64)
    if (
        panel not in ("muct", "fei")
        or x.ndim != 3
        or len(x) < 2
        or x.shape[1] != 10
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected ten complete original views per person")
    owner = x.mean(1, keepdims=True)
    within = x - owner
    condition = within.mean(0, keepdims=True)
    interaction = within - condition
    result = {
        "total": _energy(x - owner.mean(0)),
        "between": _energy(owner - owner.mean(0)),
        "within": _energy(within),
        "condition": _energy(condition),
        "interaction": _energy(interaction),
    }
    # Mean inner product of centered responses for all distinct pairs of people.
    result["condition_cross"] = result["condition"] - result["interaction"] / (
        len(x) - 1
    )
    if panel == "muct":
        result.update(_effects(condition))
        result.update({f"owner_{k}": v for k, v in _effects(interaction).items()})
    for j in range(10):
        result[f"within_view_{j + 1:02d}"] = _energy(within[:, j]) / 10
    return result


def measure(panel, centered, predicted, matrix):
    """Compare before/after in the same units. Final includes WCCN and L2."""
    residual = centered - predicted
    stages = {
        "before": traces(centered, panel),
        "prediction": traces(predicted, panel),
        "after": traces(residual, panel),
        "final": traces(_unit(residual @ matrix), panel),
    }
    result = {}
    for key, baseline in stages["before"].items():
        if abs(baseline) < 1e-14:
            raise ValueError(f"Undefined fractional reduction for {key}")
        values = {stage: table[key] for stage, table in stages.items()}
        values["removed"] = 1 - values["after"] / baseline
        result[key] = values
    return result


def _evaluate(runs, panel, seed):
    path = runs / f"quality/channel-models/{panel}-{seed}.npz"
    head, _ = channel_export._head(path)
    _, _, check = channel_transfer.split(panel)
    z, u = channel_transfer.features(runs, panel, seed)
    centered = z[check, 0] - head["mu_z"]
    predicted = (u[check, 0] - head["mu_u"]) @ head["B"]
    return measure(panel, centered, predicted, head["matrix"])


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for panel in ("muct", "fei"):
        results = {s: _evaluate(runs, panel, s) for s in image_train.SEEDS}
        reference = next(iter(results.values()))
        # Mean of paired fractional changes, not a ratio of mean traces.
        results["mean"] = {
            key: {k: np.mean([v[key][k] for v in results.values()]) for k in values}
            for key, values in reference.items()
        }
        for seed, table in results.items():
            for key, values in table.items():
                rows.append({"panel": panel, "seed": seed, "component": key, **values})
    out.mkdir(parents=True)
    metric_study._save(out / "test.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
