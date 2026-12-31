"""CFP post hoc nuisance estimation using the first 100 owners only.

Primary comparison: pose vs midpoint and raw, 1F-P, transfer at 1e-4.
Each owner supplies one centered difference of the two role means.
Front-only and mismatched owners are controls for direction specificity.
A secondary within-owner model pools all 14 frames after fitting owner
and role fixed effects. Neither model uses test yaw, scores or negatives.
"""

from typing import NamedTuple

import numpy as np

from .benchmark import cutoff, rates
from .cfp import unit, views


class Metric(NamedTuple):
    center: np.ndarray
    whitening: np.ndarray | None = None
    shrinkage: float | None = None

    def apply(self, z):
        x = z - self.center
        if self.whitening is not None:
            x = x @ self.whitening
        return unit(x)


def oas(residual, degrees):
    """Chen et al. (2010), Eq. 23, with residual degrees of freedom."""
    d = residual.shape[-1]
    x = residual.reshape(-1, d)
    cov = x.T @ x / degrees
    trace = np.trace(cov)
    second = (cov * cov).sum()
    numerator = (1 - 2 / d) * second + trace**2
    denominator = (degrees + 1 - 2 / d) * (second - trace**2 / d)
    if numerator >= denominator:
        # A scalar multiple of the identity cancels under unit normalization.
        return np.eye(d), 1.0
    alpha = numerator / denominator
    values, basis = np.linalg.eigh(cov)
    shrunk = (1 - alpha) * values.clip(min=0) + alpha * trace / d
    return (basis / np.sqrt(shrunk)) @ basis.T, float(alpha)


def fit_metrics(z):
    n = len(z)
    f, p = z[:, :10].mean(1), z[:, 10:].mean(1)
    role = np.stack([f.mean(0), p.mean(0)])
    slots = np.array([0] * 10 + [1] * 4)
    midpoint = (role - role.mean(0))[slots]
    models = {"midpoint": Metric(midpoint), "role": Metric(role[slots])}
    for name, delta in {
        "pose": p - f,
        "front_only": z[:, :5].mean(1) - z[:, 5:10].mean(1),
        "wrong_owner": np.roll(p, 1, axis=0) - f,
    }.items():
        models[name] = Metric(midpoint, *oas(delta - delta.mean(0), n - 1))
    centered = z - midpoint
    residual = centered - centered.mean(1, keepdims=True)
    models["within"] = Metric(midpoint, *oas(residual, 13 * n - 1))
    return models


def single(z):
    f = z[:, :4].swapaxes(0, 1)
    p = z[:, 10:].swapaxes(0, 1)
    return p[None] @ unit(f)[:, None].swapaxes(-1, -2)


def scores(z):
    """1F uses all 4 probes, F+P excludes its own enrolled profile."""
    f, p, q = views(z, "profile")
    return {
        "1F": single(z),
        "FP": q @ unit(f + p)[:, None].swapaxes(-1, -2),
    }


def validation_scores(fit, data):
    """One-image comparison for validation.run across repeated owner splits."""
    models = fit_metrics(fit.z)
    out = {"baseline": single(data.z)}
    for key in ("midpoint", "pose", "within"):
        out[key] = single(models[key].apply(data.z))
    return out


def run(panel):
    rows = []
    for encoder, data in panel.items():
        z = data.z
        if z.ndim != 3 or z.shape[:2] != (474, 14):
            raise ValueError("Expected the frozen CFP split")
        models = fit_metrics(z[:100])
        raw_cal, raw_test = scores(z[100:304]), scores(z[304:])
        for name, metric in {"raw": None, **models}.items():
            cal = raw_cal if metric is None else scores(metric.apply(z[100:304]))
            test = raw_test if metric is None else scores(metric.apply(z[304:]))
            for case, s in test.items():
                same = np.eye(s.shape[-1], dtype=bool)
                true = s[..., same]
                nearest = np.where(same, -np.inf, s).max(-1)
                for rule, source, baseline in (
                    ("transfer", cal[case], raw_cal[case]),
                    ("roc", s, raw_test[case]),
                ):
                    for den in (10000, 1000):
                        ref = raw_test[case] > cutoff(baseline, den)
                        threshold = cutoff(source, den)
                        hit = s > threshold
                        rows.append(
                            {
                                "encoder": encoder,
                                "case": case,
                                "method": name,
                                "rule": rule,
                                "denom": den,
                                "shrinkage": None
                                if metric is None
                                else metric.shrinkage,
                                "threshold": threshold,
                                "avg_true": true.mean(),
                                "avg_nearest": nearest.mean(),
                                "margin": (true - nearest).mean(),
                                "new_fa": int((~same & hit & ~ref).sum()),
                                "removed_fa": int((~same & ~hit & ref).sum()),
                                **rates(hit, ref[..., same]),
                            }
                        )
    return rows
