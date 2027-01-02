"""One-pass channel residuals under the locked CHANNEL_TRANSFER design."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import camera_scores, image_train, metric_head, metric_study, quality_muct
from .quality_alignment import _unit

GRID = (0.1, 1, 10, 30, 100, 300, 1000)
PRIMARY = ("matched", "channel")
METHODS = (*PRIMARY, "raw", "original", "global", "pooled", "augmentation", "shuffle")
MEASURES = (*quality_muct.METRICS, "tar_strict", "fmr_strict")


def split(panel):
    if panel == "muct":
        dev, check = camera_scores.split(np.arange(276))
        return dev[:69], dev[69:], check
    if panel == "fei":
        return tuple(np.split(np.random.default_rng(8101).permutation(200), [50, 100]))
    raise ValueError("Unknown panel")


def layout(panel, held):
    a, b = np.indices((5, 5))
    if held is None:
        mask = np.ones_like(a, dtype=bool)
        return np.arange(10), mask, mask
    if panel == "muct" and held in range(5):
        keep = np.arange(10) % 5 != held
        unseen = (a == held) ^ (b == held)
        return np.flatnonzero(keep), (a != b) & ~unseen, unseen
    if panel == "fei" and held == "ends":
        unseen = (a == 0) | (b == 4)
        return np.arange(1, 9), ~unseen, unseen
    raise ValueError("Unknown held condition")


def features(runs, panel, seed):
    n = sum(map(len, split(panel)))
    with np.load(
        runs / f"quality/layers/{panel}-{seed}.npz", allow_pickle=False
    ) as archive:
        z, u = archive["z"], archive["u11"]
    if z.shape != (n, 3, 10, 512) or u.shape != z.shape or not np.isfinite(u).all():
        raise ValueError("Expected paired orig/flip/zoom features")
    if not np.allclose(np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit features")
    return _unit(z), u.astype(float)


def regression(z, u, method):
    """Residualize only the fitting pairs, never use an identity at inference."""
    axes = {
        "channel": (2,),
        "global": (0, 1, 2),
        "pooled": (1, 2),
        "augmentation": (1,),
        "shuffle": (2,),
    }
    if method not in axes:
        raise ValueError("Unknown regression")
    a = u - u.mean(axes[method], keepdims=True)
    b = z - z.mean(axes[method], keepdims=True)
    if method == "shuffle":
        ix = np.random.default_rng(8102).permuted(
            np.broadcast_to(np.arange(a.shape[2]), a.shape[:3]), axis=2
        )
        a = np.take_along_axis(a, ix[..., None], axis=2)
    a, b = (x.reshape(-1, x.shape[-1]) for x in (a, b))
    gram = a.T @ a
    ridge = np.trace(gram) / len(gram)
    if not ridge > 0:
        raise ValueError("No variation to regress on")
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), a.T @ b)


@dataclass(frozen=True)
class Adapter:
    B: np.ndarray
    mu_u: np.ndarray
    mu_z: np.ndarray
    eig: np.ndarray
    axes: np.ndarray

    def residual(self, z, u):
        return (z - self.mu_z) - (u - self.mu_u) @ self.B

    def scale(self, strength):
        return (1 + strength * self.eig) ** -0.5

    def matrix(self, strength):
        return (self.axes * self.scale(strength)) @ self.axes.T

    def encode(self, z, u, strength):
        return _unit(self.residual(z, u) @ self.matrix(strength))


def fit(z, u, method):
    variants = (3, 5) if method in PRIMARY else (3,)
    if (
        z.ndim != 4
        or u.shape != z.shape
        or z.shape[1] not in variants
        or z.shape[2] < 2
    ):
        raise ValueError("Expected matching [owner,transform,view,dimension] features")
    n, _, _, d = z.shape
    zero = np.zeros((d, d))
    if method == "raw":
        return Adapter(zero, np.zeros(d), np.zeros(d), np.zeros(d), np.eye(d))
    if method == "original":
        z, u = z[:, :1], u[:, :1]
    B = zero if method in ("original", "matched") else regression(z, u, method)
    mu_z, mu_u = (t[:, 0].mean((0, 1)) for t in (z, u))
    r = z - u @ B
    w = metric_head._unit_trace(metric_head._within(r.reshape(n, -1, d)))
    vals, axes = np.linalg.eigh(d * w)
    return Adapter(B, mu_u, mu_z, vals.clip(min=0), axes)


def pairs(x, mask):
    a, b = np.where(mask)
    n = len(x)
    left = x[:, :5].reshape(n * 5, -1)
    right = x[:, 5:].reshape(n * 5, -1)
    return (
        (left @ right.T)
        .reshape(n, 5, n, 5)
        .transpose(0, 2, 1, 3)[:, :, a, b]
        .clip(-1, 1)
    )


def calibrate(scores):
    n = len(scores)
    neg = scores[~np.eye(n, dtype=bool)].ravel()
    pos = scores[np.arange(n), np.arange(n)].ravel()
    k = len(neg) // 1000
    tail = np.sort(np.partition(-neg, k)[: k + 1])
    above = np.searchsorted(tail, -pos, side="right")
    area = -np.log10(np.clip(1000 * above / len(neg), 0.1, 1)).mean()
    return area, -tail[k], -tail[len(neg) // 2000]


def select(panel, data, held, method):
    train, val, _ = split(panel)
    return select_owners(panel, data, held, method, train, val)


def select_owners(panel, data, held, method, train, val):
    """Allow a sensitivity analysis to remove rows without reassigning owners."""
    for rows, allowed in zip((train, val), split(panel)[:2], strict=True):
        if (
            not len(rows)
            or len(np.unique(rows)) != len(rows)
            or not np.isin(rows, allowed).all()
        ):
            raise ValueError("Invalid subset of the locked partition")
    keep, seen, _ = layout(panel, held)
    models, records = {}, []
    grid = (0,) if method == "raw" else GRID
    for seed, (z, u) in data.items():
        model = fit(z[train][:, :, keep], u[train][:, :, keep], method)
        models[seed] = model
        # Held slots are never used for fitting or selecting a strength.
        base = np.zeros((len(val), 10, z.shape[-1]))
        base[:, keep] = (
            model.residual(z[val, 0][:, keep], u[val, 0][:, keep]) @ model.axes
        )
        for strength in grid:
            out = np.zeros_like(base)
            out[:, keep] = _unit(base[:, keep] * model.scale(strength))
            area, cut, strict = calibrate(pairs(out, seen))
            records.append(
                {
                    "held": "all" if held is None else held,
                    "method": method,
                    "seed": seed,
                    "strength": strength,
                    "log_tar": area,
                    "cut": cut,
                    "strict": strict,
                }
            )
    best = max(
        grid,
        key=lambda s: np.mean([r["log_tar"] for r in records if r["strength"] == s]),
    )
    for r in records:
        r["selected"] = int(r["strength"] == best)
    return records, models


def save_model(path, model, record):
    with path.open("xb") as f:
        np.savez(
            f,
            B=model.B,
            mu_u=model.mu_u,
            mu_z=model.mu_z,
            matrix=model.matrix(record["strength"]),
            cut=record["cut"],
        )


def measure(scores, weights, cut, strict):
    rates = camera_scores._stratum(scores, weights, np.full(len(weights), cut))
    n = len(scores)
    pos = (scores[np.arange(n), np.arange(n)] > strict).sum(1)
    neg = (scores > strict).sum(2)
    np.fill_diagonal(neg, 0)
    total = (n * n - (weights**2).sum(1)) * scores.shape[-1]
    rates["tar_strict"] = (weights @ pos) / (n * scores.shape[-1])
    rates["fmr_strict"] = ((weights @ neg) * weights).sum(1) / total
    return np.stack([rates[k] for k in MEASURES])


def summary(draws):
    row = {}
    for key, values in zip(MEASURES, draws, strict=True):
        lo, hi = np.quantile(values[1:], [0.025, 0.975])
        row.update({key: values[0], key + "_low": lo, key + "_high": hi})
    return row


def run(runs, panel, out):
    data = {seed: features(runs, panel, seed) for seed in image_train.SEEDS}
    _, val, test = split(panel)
    models = runs / "quality/channel-models"
    models.mkdir(parents=True, exist_ok=True)
    weights = camera_scores._draws(len(val), len(test), 2000, 8103, 5)[1]
    selections, points = [], []
    draws = defaultdict(list)
    helds = range(5) if panel == "muct" else ("ends",)
    for held in (None, *helds):
        group = "main" if held is None else "held"
        mask = layout(panel, held)[2]
        for method in METHODS if held is None else PRIMARY:
            records, adapters = select(panel, data, held, method)
            selections.extend(records)
            selected = [r for r in records if r["selected"]]
            for r in selected:
                seed = r["seed"]
                z, u = data[seed]
                model = adapters[seed]
                if held is None and method == "channel":
                    save_model(models / f"{panel}-{seed}.npz", model, r)
                x = model.encode(z[test, 0], u[test, 0], r["strength"])
                scores = pairs(x, mask)
                values = measure(scores, weights, r["cut"], r["strict"])
                draws[group, method].append(values)
                points.append(
                    {
                        **r,
                        "val_log_tar": r["log_tar"],
                        "genuine": len(test) * mask.sum(),
                        "impostors": len(test) * (len(test) - 1) * mask.sum(),
                        **dict(zip(MEASURES, values[:, 0], strict=True)),
                    }
                )
            print(
                panel,
                held,
                method,
                selected[0]["strength"],
                np.mean([r["log_tar"] for r in selected]),
                np.mean([v[0, 0] for v in draws[group, method]]),
                flush=True,
            )
    scores, effects = [], []
    for (group, method), arr in draws.items():
        avg = np.mean(arr, axis=0)
        scores.append(dict(group=group, method=method, **summary(avg)))
        if method != "channel":
            delta = np.asarray(draws[group, "channel"]) - np.asarray(arr)
            per_seed = delta[:, 0, 0].reshape(-1, len(data)).mean(0)
            effects.append(
                dict(
                    group=group,
                    other=method,
                    positive_seeds=int((per_seed > 0).sum()),
                    **summary(delta.mean(0)),
                )
            )
    out.mkdir(parents=True)
    for name, rows in (
        ("selection", selections),
        ("points", points),
        ("scores", scores),
        ("effects", effects),
    ):
        metric_study._save(out / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", choices=("muct", "fei"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.runs, args.panel, args.out)
