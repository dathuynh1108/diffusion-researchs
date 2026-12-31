"""Privileged multi-view score distillation for one frontal and one profile.

The other encoder is used only on fit owners. A student adds a ridge correction
to its cosine score using yaw and cohort statistics. No inference-time feature
depends on the other identities being evaluated.
"""

import numpy as np

from .benchmark import cutoff, rates
from .cfp import unit


def _pairs(front, profile):
    # (frontal slot, profile slot, probe owner, gallery owner), as in transfer.
    return profile[None] @ front[:, None].swapaxes(-2, -1)


def privileged(z):
    """Each target omits both focal shots and uses the other 9 F and 3 P."""
    front = unit(z[:, :10].sum(1, keepdims=True) - z[:, :4])
    profile = unit(z[:, 10:].sum(1, keepdims=True) - z[:, 10:])
    return _pairs(front.swapaxes(0, 1), profile.swapaxes(0, 1))


def _moments(probe, gallery, training):
    # Arrays are slot x owner x cohort. During fit, exclude BOTH trial owners
    # from both reference distributions, even for different-owner trials.
    n = probe.shape[-1]
    if training:
        eye = np.eye(n)
        probe = probe * (1 - eye)
        gallery = gallery * (1 - eye)
        count = n - 2 + eye
    else:
        count = n

    def average(x):
        total = x.sum(-1, keepdims=True)
        return (total - x if training else total) / count

    def stats(x):
        mean = average(x)
        sd = np.sqrt(np.maximum(average(x**2) - mean**2, 1e-12))
        return mean, sd

    pm, ps = (x[None] for x in stats(probe))
    fm, fs = (x[:, None].swapaxes(-1, -2) for x in stats(gallery))
    covariance = _pairs(gallery, probe) / count - pm * fm
    return pm, ps, fm, fs, covariance


def design(fit, data, *, training=False):
    """Student features and conventional controls on the exact same trials."""
    front, profile = data.z[:, :4].swapaxes(0, 1), data.z[:, 10:].swapaxes(0, 1)
    f_ref, p_ref = fit.z[:, :10].mean(1), fit.z[:, 10:].mean(1)
    cosine = _pairs(front, profile)
    pm, ps, fm, fs, cov = _moments(
        profile @ unit(f_ref).T, front @ unit(p_ref).T, training
    )
    f_yaw = data.yaw[:, :4].T[:, None, None, :]
    p_yaw = data.yaw[:, 10:].T[None, :, :, None]
    features = (pm, ps, fm, fs, cov, abs(f_yaw), abs(p_yaw), abs(f_yaw - p_yaw))
    controls = {"baseline": cosine}
    if not training:
        controls["role"] = _pairs(
            unit(front - f_ref.mean(0)), unit(profile - p_ref.mean(0))
        )
        controls["s_norm"] = ((cosine - pm) / ps + (cosine - fm) / fs) / 2
    return controls, np.stack(np.broadcast_arrays(*features), axis=-1)


def fit_heads(student, teacher):
    controls, features = design(student, student, training=True)
    score = controls["baseline"]
    cross = privileged(teacher.z)
    targets = {
        "self": privileged(student.z),
        "cross": cross,
        "cross_swap": np.roll(cross, (1, 1), axis=(-2, -1)),
    }
    # Label-only regression maps each class to its mean cosine. Distillation
    # preserves those means, adding half a within-class teacher deviation in
    # student units. Class weights balance mean squared standardized errors.
    response = np.empty((*score.shape, 1 + len(targets)))
    weights = np.empty_like(score)
    same = np.eye(len(student.z), dtype=bool)
    for mask in (same, ~same):
        s = score[..., mask]
        scale = max(s.std(), 1e-6)
        weights[..., mask] = 1 / (s.size * scale**2)
        hard = s.mean() - s
        response[..., mask, 0] = hard
        for j, teacher_score in enumerate(targets.values(), 1):
            t = teacher_score[..., mask]
            residual = (t - t.mean()) / max(t.std(), 1e-6)
            response[..., mask, j] = hard + 0.5 * scale * residual

    x = features.reshape(score.size, -1)
    y = response.reshape(score.size, -1)
    w = weights.ravel() / weights.sum()
    center = w @ x
    x = x - center
    scale = np.sqrt(np.maximum(w @ (x**2), 1e-12))
    x /= scale
    xtw = x.T * w
    coef = np.linalg.solve(xtw @ x + 0.1 * np.eye(x.shape[1]), xtw @ y)
    return center, dict(zip(("hard", *targets), coef.T / scale, strict=True))


def matrices(fit, data, heads):
    center, weights = heads
    scores, x = design(fit, data)
    x -= center
    for name, w in weights.items():
        scores[name] = scores["baseline"] + x @ w
    return scores


def run(panel) -> list[dict]:
    rows = []
    for encoder, other in (("cnn", "vit"), ("vit", "cnn")):
        data = panel[encoder]
        fit = data[:100]
        heads = fit_heads(fit, panel[other][:100])
        cal = matrices(fit, data[100:304], heads)
        test = matrices(fit, data[304:], heads)
        for rule, source in (("roc", test), ("transfer", cal)):
            for den in (10000, 1000):
                thresholds = {name: cutoff(s, den) for name, s in source.items()}
                accepted = {
                    name: score > thresholds[name] for name, score in test.items()
                }
                base = accepted["baseline"].diagonal(axis1=-2, axis2=-1)
                hard = accepted["hard"].diagonal(axis1=-2, axis2=-1)
                for name, score in test.items():
                    hit = score.diagonal(axis1=-2, axis2=-1)
                    nearest = np.where(np.eye(score.shape[-1]), -np.inf, score).max(-1)
                    vs_hard = rates(accepted[name], hard)
                    rows.append(
                        dict(
                            encoder=encoder,
                            case="one_front",
                            rule=rule,
                            denom=den,
                            method=name,
                            avg_true=float(hit.mean()),
                            avg_nearest=float(nearest.mean()),
                            margin=float((hit - nearest).mean()),
                            threshold=thresholds[name],
                            **rates(accepted[name], base),
                            fixed_vs_hard=vs_hard["fixed"],
                            lost_vs_hard=vs_hard["lost"],
                        )
                    )
    return rows
