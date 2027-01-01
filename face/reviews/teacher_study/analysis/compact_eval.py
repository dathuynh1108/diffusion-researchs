"""Single-image CFP evaluation with separate transferred and test ROC cutoffs."""

import numpy as np

from .benchmark import cutoff, rates
from .single_stats import summarize


def scores(z):
    """Cosine for every profile/frontal slot, with profile owners on rows."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 3 or z.shape[1] != 14 or not z.size:
        raise ValueError("Expected nonempty [owner,14,dimension] embeddings")
    if not np.allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6):
        raise ValueError("Expected finite unit embeddings")
    profiles = z[:, 10:].transpose(1, 0, 2)
    frontals = z[:, :10].transpose(1, 2, 0)
    return (profiles[:, None] @ frontals).reshape(40, len(z), len(z))


def evaluate(cal, test, *, reps):
    """Use independent calibration cuts for fixed counts and test cuts for ROC."""
    cal, test = np.asarray(cal, dtype=float), np.asarray(test, dtype=float)
    for panel in (cal, test):
        if (
            panel.ndim != 3
            or len(panel) != 40
            or panel.shape[1] != panel.shape[2]
            or panel.shape[1] < 2
        ):
            raise ValueError("Expected [40,n,n] scores with at least two owners")
    samples = summarize(test, reps=reps)
    stats = {"log_tar": float(samples["log_tar"][0])}
    for denom in (1000, 10000):
        threshold = cutoff(cal, denom)
        fixed_accept = test > threshold
        ref = fixed_accept.diagonal(axis1=1, axis2=2)
        fixed = rates(fixed_accept, ref)
        roc = rates(test > cutoff(test, denom), ref)
        stats.update(
            {
                "genuine": roc["genuine"],
                "impostors": roc["impostors"],
                f"tar_{denom}": roc["tar"],
                f"tp_{denom}": roc["tp"],
                f"fa_{denom}": roc["fa"],
                f"threshold_{denom}": threshold,
                f"fixed_tp_{denom}": fixed["tp"],
                f"fixed_fa_{denom}": fixed["fa"],
            }
        )
    return stats, samples


def contrasts(samples, lhs, rhs):
    """Paired sum(lhs) minus sum(rhs), in rate units, with 95% percentile limits.

    All methods must have used identical owner order, draw count and seed.
    Entry zero is the point estimate and never enters the bootstrap percentiles.
    """
    if len(lhs) not in (1, 2) or len(rhs) not in (1, 2):
        raise ValueError("Expected one or two names per side")
    metrics = ("log_tar", "tar_1000", "tar_10000")
    values = np.asarray(
        [[samples[name][key] for key in metrics] for name in (*lhs, *rhs)], dtype=float
    )
    if values.ndim != 3 or values.shape[-1] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected a point estimate and finite paired draws")
    delta = values[: len(lhs)].sum(0) - values[len(lhs) :].sum(0)
    result = {}
    for metric, draws in zip(metrics, delta, strict=True):
        low, high = np.quantile(draws[1:], [0.025, 0.975])
        result[f"{metric}_delta"] = float(draws[0])
        result[f"{metric}_low"] = float(low)
        result[f"{metric}_high"] = float(high)
    return result
