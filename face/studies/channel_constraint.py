"""Development-only channel probe with exact preservation of training centers."""

import argparse
from pathlib import Path

import numpy as np

from . import channel_sources, channel_variation, image_train, metric_head, metric_study
from . import channel_transfer as ct
from .channel_screen import screen as screen_labels
from .quality_alignment import _unit


def constrained(z, u, *, penalty=None):
    """Exact constraint or finite trace-scaled penalty, both on original centers."""
    d = u.shape[-1]
    centers = u[:, 0].mean(1) - u[:, 0].mean((0, 1))
    a, b = (channel_sources.differences(x, "channel").reshape(-1, d) for x in (u, z))
    gram = a.T @ a
    ridge = np.trace(gram) / d
    if not ridge > 0:
        raise ValueError("No variation to regress on")
    h = gram + ridge * np.eye(d)
    cross = a.T @ b
    if penalty is not None:
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("Expected finite nonnegative center penalty")
        if not penalty:
            return np.linalg.solve(h, cross)
        q = np.trace(gram) * metric_head._unit_trace(centers.T @ centers)
        return np.linalg.solve(h + penalty * q, cross)
    _, singular, vt = np.linalg.svd(centers, full_matrices=True)
    tol = singular[0] * max(centers.shape) * np.finfo(singular.dtype).eps
    basis = vt[np.count_nonzero(singular > tol) :].T
    if not basis.shape[1]:
        return np.zeros_like(cross)
    return basis @ np.linalg.solve(basis.T @ h @ basis, basis.T @ cross)


def _models(z, u, panel):
    for name, _, B in channel_sources.alternatives(z, u, panel):
        if name in (*ct.PRIMARY, "center_penalty_1", "center_penalty_10"):
            yield name, B
    for factor in (1, 10):
        yield f"original_penalty_{factor}", constrained(z, u, penalty=factor)
    yield "constrained", constrained(z, u)


def _development(runs, panel, seed, parts):
    train, val, _ = parts
    path = runs / f"quality/layers/{panel}-{seed}.npz"
    with np.load(path, allow_pickle=False) as archive:
        z, u = archive["z"], archive["u11"]
        fit = _unit(z[train]), u[train].astype(float)
        validation = _unit(z[val, 0]), u[val, 0].astype(float)
    return fit, validation


def _diagnostics(panel, baseline, predicted):
    """Pre-WCCN traces centered over the owners of each split for reporting only."""
    before = channel_variation.traces(baseline, panel)
    prediction = channel_variation.traces(predicted, panel)
    after = channel_variation.traces(baseline - predicted, panel)
    return {
        "between_removed": 1 - after["between"] / before["between"],
        "predicted_between_ratio": prediction["between"] / before["between"],
        "within_removed": 1 - after["within"] / before["within"],
    }


def _drift(x, p, scale):
    """Relative shift of owner means after applying the same WCCN and L2."""
    baseline = _unit(x * scale).mean(1)
    corrected = _unit((x - p) * scale).mean(1)
    return np.linalg.norm(corrected - baseline) / np.linalg.norm(baseline)


def screen(runs, panel, seed, *, parts=None):
    if parts is None:
        parts = ct.split(panel)
    (z, u), (vz, vu) = _development(runs, panel, seed, parts)
    mu_z, mu_u = (x[:, 0].mean((0, 1)) for x in (z, u))
    mask = ct.layout(panel, None)[1]
    d = z.shape[-1]
    for name, B in _models(z, u, panel):
        residual = z - u @ B
        scatter = metric_head._within(residual.reshape(len(z), -1, d))
        eig, axes = np.linalg.eigh(d * metric_head._unit_trace(scatter))
        adapter = ct.Adapter(B, mu_u, mu_z, eig.clip(min=0), axes)
        base = adapter.residual(vz, vu) @ axes
        areas = [
            ct.calibrate(ct.pairs(_unit(base * adapter.scale(s)), mask))[0]
            for s in ct.GRID
        ]
        metrics = {}
        for label, x, y in (("train", z[:, 0], u[:, 0]), ("val", vz, vu)):
            stats = _diagnostics(panel, x - mu_z, (y - mu_u) @ B)
            metrics.update({f"{label}_{key}": value for key, value in stats.items()})
        # Evaluate in each spectral basis. Orthogonal rotation preserves the
        # Frobenius ratio and commutes with row-wise normalization.
        x = (z[:, 0] - mu_z) @ axes
        p = ((u[:, 0] - mu_u) @ B) @ axes
        metrics["train_l2_center_drift"] = [
            _drift(x, p, adapter.scale(s)) for s in ct.GRID
        ]
        yield name, areas, metrics


def run(runs, out, *, screened=False):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for panel in ("muct", "fei"):
        parts = screen_labels(runs, panel)[0] if screened else ct.split(panel)
        screens = [screen(runs, panel, seed, parts=parts) for seed in image_train.SEEDS]
        for group in zip(*screens, strict=True):
            names, areas, metrics = zip(*group, strict=True)
            means = np.mean(areas, axis=0)
            best = np.argmax(means)
            if len(set(names)) != 1:
                raise ValueError("Different model order across seeds")
            stats = {k: np.mean([m[k] for m in metrics], axis=0) for k in metrics[0]}
            stats["train_l2_center_drift"] = stats["train_l2_center_drift"][best]
            rows.append(
                {
                    "panel": panel,
                    "method": names[0],
                    "power": 0.5,
                    "strength": ct.GRID[best],
                    "log_tar": means[best],
                    **stats,
                }
            )
    out.mkdir(parents=True)
    metric_study._save(out / "best.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screened", action="store_true")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
