"""Cross-pose, single-pair verification with a tail-weighted logistic residual.

The first three features subtract their expected values under a shared random
rotation of both unit vectors, conditional on cosine. Fourth moments measure
channel concentration, not independently observed face image quality.
"""

from dataclasses import dataclass

import numpy as np

from .benchmark import cutoff, rates
from .cfp import Panel, unit


def pair_features(views: Panel, fronts: int):
    """Order matches transfer.matrices: frontal slot, profile slot, probe, claim."""
    f = unit(views.z[:, :fronts]).swapaxes(0, 1)[:, None]
    q = views.z[:, 10:].swapaxes(0, 1)[None, :]
    d = f.shape[-1]
    s = q @ f.swapaxes(-1, -2)
    a = np.arcsin(np.clip(s, -1, 1))
    x = np.empty((*s.shape, 7))
    x[..., 0] = np.sign(q) @ np.sign(f).swapaxes(-1, -2) / d - 2 * a / np.pi
    x[..., 1] = np.abs(q) @ np.abs(f).swapaxes(-1, -2) - 2 * (np.cos(a) + s * a) / np.pi
    x[..., 2] = (d + 2) * (q**2 @ (f**2).swapaxes(-1, -2)) - (1 + 2 * s**2)
    x[..., 3] = (d + 2) * (q**4).sum(-1)[..., None]
    x[..., 4] = (d + 2) * (f**4).sum(-1)[..., None, :]
    yaw = np.sin(np.deg2rad(views.yaw))
    u = yaw[:, 10:].T[None, :, :, None]
    v = yaw[:, :fronts].T[:, None, None, :]
    x[..., 5] = np.abs(u - v)
    x[..., 6] = u * v
    return s, x


def fit_residual(pos, neg, pos_logit, neg_logit, *, tail):
    """Minimize two class-mean softplus losses plus 0.25/2 times squared weights.

    Use all positives. With tail=True recompute the upper 1% of the negative
    loss at every step. This is a surrogate, not an estimate of FMR at 1e-4.
    The fitted intercept is a training nuisance. Deployment uses its own cutoff.
    """
    w = np.zeros(pos.shape[1])
    count = max(1, len(neg) // 100) if tail else len(neg)
    b = 0.5 * (pos_logit.mean() + np.partition(neg_logit, -count)[-count:].mean())
    for _ in range(50):
        zp = pos_logit + pos @ w - b
        zn = neg_logit + neg @ w - b
        if tail:
            hard = np.argpartition(zn, -count)[-count:]
            xn, zn = neg[hard], zn[hard]
        else:
            xn = neg
        gp = -np.exp(-np.logaddexp(0, zp)) / len(zp)
        gn = np.exp(-np.logaddexp(0, -zn)) / count
        w -= 0.25 * (pos.T @ gp + xn.T @ gn + 0.25 * w)
        b += 0.25 * (gp.sum() + gn.sum())
    return w


@dataclass(frozen=True)
class TailModel:
    center: np.ndarray
    scale: np.ndarray
    weights: dict[str, np.ndarray]

    @classmethod
    def fit(cls, views: Panel):
        s, x = pair_features(views, 10)
        same = np.eye(len(views.z), dtype=bool)
        neg = x[..., ~same, :].reshape(-1, x.shape[-1])
        center, scale = neg.mean(0), neg.std(0)
        scale[scale < 1e-10] = 1
        x = np.clip((x - center) / scale, -4, 4)
        pos = x[..., same, :].reshape(-1, x.shape[-1])
        neg = x[..., ~same, :].reshape(-1, x.shape[-1])
        pos_logit = s[..., same].ravel() / 0.05
        neg_logit = s[..., ~same].ravel() / 0.05
        weights = {}
        for name, subset, tail in (
            ("balanced", slice(None), False),
            ("tail_channels", slice(0, 5), True),
            ("tail_yaw", slice(5, 7), True),
            ("tail_joint", slice(None), True),
        ):
            w = np.zeros(x.shape[-1])
            w[subset] = fit_residual(
                pos[:, subset], neg[:, subset], pos_logit, neg_logit, tail=tail
            )
            weights[name] = w
        return cls(center, scale, weights)

    def scores(self, views: Panel):
        s, x = pair_features(views, 4)
        x = np.clip((x - self.center) / self.scale, -4, 4)
        return {
            "baseline": s,
            **{name: s + 0.05 * (x @ w) for name, w in self.weights.items()},
        }


def run(panel):
    """Fit, calibrate and evaluate on 100, 204 and 170 disjoint identities."""
    rows = []
    for encoder, views in panel.items():
        if views.z.shape[:2] != (474, 14) or views.yaw.shape != (474, 14):
            raise ValueError("Expected the locked 474-owner roster with yaw")
        model = TailModel.fit(views[:100])
        cal = model.scores(views[100:304])
        test = model.scores(views[304:])
        same = np.eye(len(views.z[304:]), dtype=bool)
        for rule, source in (("roc", test), ("transfer", cal)):
            for den in (10000, 1000):
                ref = test["baseline"][..., same] > cutoff(source["baseline"], den)
                for method, s in test.items():
                    t = cutoff(source[method], den)
                    accepted = s > t
                    false = (accepted & ~same).sum((0, 1))
                    rows.append(
                        dict(
                            encoder=encoder,
                            method=method,
                            rule=rule,
                            denom=den,
                            threshold=t,
                            fa_pairs=int(np.count_nonzero(false)),
                            max_fa_claim=int(false.sum(0).max()),
                            max_fa_probe=int(false.sum(1).max()),
                            **rates(accepted, ref),
                        )
                    )
    return rows
