"""Point estimates and paired owner-bootstrap contrasts for one metric panel."""

import numpy as np

from .image_report import SEEDS

RATES = (
    "log_tar",
    "tar_1000",
    "roc_1000",
    "far_1000",
    "tar_10000",
    "roc_10000",
    "far_10000",
)
METRICS = (*RATES, "threshold_1000", "threshold_10000")


def _stack(results):
    """Index each method by the same [seed, metric, draw] axes."""
    if not results:
        raise ValueError("Expected at least one method")
    grouped = {}
    size = None
    for method, runs in results.items():
        if set(runs) != set(SEEDS):
            raise ValueError(f"Expected seeds 42 through 45 for {method}")
        rows = []
        for seed in SEEDS:
            scores = runs[seed]
            if set(scores) != set(METRICS):
                raise ValueError(f"Missing or unexpected metrics for {method} {seed}")
            values = np.stack([scores[key] for key in METRICS])
            if (
                values.ndim != 2
                or values.shape[1] < 2
                or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid point or draws for {method} {seed}")
            if size is None:
                size = values.shape[1]
            if size != values.shape[1]:
                raise ValueError(f"Unpaired draw count for {method} {seed}")
            rows.append(values)
        grouped[method] = np.stack(rows, dtype=np.float64)
    return grouped


def _radius(grouped, primary):
    """Max absolute centered log-TAR change across the primary family per draw."""
    if not primary:
        return 0.0
    index = METRICS.index("log_tar")
    effects = np.stack(
        [
            (grouped[left][:, index] - grouped[right][:, index]).mean(0)
            for left, right in primary
        ]
    )
    maxima = np.abs(effects[:, 1:] - effects[:, :1]).max(axis=0)
    return float(np.quantile(maxima, 0.95))


def summarize(results, contrasts, primary):
    """Return method points and left-minus-right intervals in original units.

    The caller pairs owner draws across methods and seeds. Index zero is
    observed. Resampled effects are averaged over the four fixed seeds before
    computing either the percentile intervals or the simultaneous band.
    """
    grouped = _stack(results)
    contrasts, primary = tuple(contrasts), set(primary)
    if not primary.issubset(contrasts):
        raise ValueError("Primary comparisons must be a subset of contrasts")
    for left, right in contrasts:
        if left not in grouped or right not in grouped:
            raise ValueError(f"Unknown method in contrast {left} - {right}")

    metrics = []
    for method, values in grouped.items():
        points = values[:, :, 0]
        for seed, point in zip(
            (*SEEDS, "mean"), (*points, points.mean(0)), strict=True
        ):
            metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    **dict(zip(METRICS, point.tolist(), strict=True)),
                }
            )

    radius = _radius(grouped, primary)
    differences = []
    for left, right in contrasts:
        for index, metric in enumerate(RATES):
            delta = grouped[left][:, index] - grouped[right][:, index]
            points = delta[:, 0]
            draws = delta.mean(0)
            mean = float(draws[0])
            lo, hi = np.quantile(draws[1:], (0.025, 0.975))
            simultaneous = metric == "log_tar" and (left, right) in primary
            differences.append(
                {
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "mean": mean,
                    "lo": float(lo),
                    "hi": float(hi),
                    "sim_lo": mean - radius if simultaneous else "",
                    "sim_hi": mean + radius if simultaneous else "",
                    "positive_seeds": int((points > 0).sum()),
                    "min_seed": float(points.min()),
                    "max_seed": float(points.max()),
                }
            )
    return metrics, differences
