"""Keep all impostors fixed when varying genuine pair composition."""

import numpy as np

from . import image_verify

LEFT, RIGHT = np.triu_indices(8, 1)
SAME = LEFT // 2 == RIGHT // 2
CROSS_FRACTION = 6 / 7


def _negative_tail(z, weights, cuts):
    # Cover the largest required ROC budget and all validation cutoffs.
    total = 32 * (len(z) ** 2 - (weights * weights).sum(1))
    limit = min(total[0], 2 * (total[0] // 1000) + 128)
    while True:
        pos, tail, a, b = image_verify._tail(z, limit)
        enough = cuts is None or cuts.min() >= tail[-1] or limit == total[0]
        if enough:
            for w, n in zip(weights, total, strict=True):
                if w[a] @ w[b] <= n // 1000:
                    break
            else:
                return pos, tail, a, b, total
        if limit == total[0]:
            raise ValueError("Insufficient negative pairs")
        limit = min(total[0], 2 * limit)


def measure(vectors, weights, calibrated=None):
    """Return point-first fractional rates. Use validation cuts for TAR only."""
    z = image_verify._panel(vectors, 8)
    if (
        weights.shape[1] != len(z)
        or not np.all(weights[0] == 1)
        or not np.all(weights.sum(1) == len(z))
        or np.any(weights < 0)
    ):
        raise ValueError("Invalid owner draws")
    pos, tail, a, b, total = _negative_tail(z, weights, calibrated)
    ranks = np.searchsorted(-tail, -pos, side="right")
    prefix = np.zeros(len(tail) + 1, dtype=np.int64)
    cuts = np.empty(len(weights)) if calibrated is None else calibrated
    fmr = np.empty(len(weights))
    log = np.empty((2, len(weights)))
    tar = np.empty_like(log)
    same = np.tile(SAME, len(z))
    for r, (w, n) in enumerate(zip(weights, total, strict=True)):
        np.cumsum(w[a] * w[b], out=prefix[1:])
        if calibrated is None:
            cuts[r] = tail[prefix[1:].searchsorted(n // 1000, side="right")]
        fmr[r] = prefix[len(tail) - tail[::-1].searchsorted(cuts[r], side="right")] / n
        # A genuine y passes at budget floor(u*n) iff #negatives >= y <= u*n.
        credit = -np.log10(np.clip(1000 * prefix[ranks] / n, 0.1, 1))
        mass = np.repeat(w, len(SAME))
        area = mass * credit
        hits = mass * (pos > cuts[r])
        for key, values in ((log, area), (tar, hits)):
            inside = values[same].sum()
            key[0, r] = inside / (4 * len(z))
            key[1, r] = (values.sum() - inside) / (24 * len(z))
    return {"threshold": cuts, "fmr": fmr, "log": log, "tar": tar}


def mix(endpoints, p):
    if not 0 <= p <= 1:
        raise ValueError("Invalid genuine mix")
    return (1 - p) * endpoints[0] + p * endpoints[1]


def radius(effects):
    return np.quantile(np.abs(effects[:, 1:] - effects[:, :1]).max(axis=0), 0.95)


def crossing(endpoints, width):
    """Estimate a root and invert a uniform band, clipped to the feasible interval."""
    a, b = endpoints
    if a == b:
        return ("", 0, 1) if abs(a) <= width else ("", "", "")
    root = -a / (b - a)
    margin = width / abs(b - a)
    left, right = max(0, root - margin), min(1, root + margin)
    point = root if 0 < root < 1 else ""
    return (point, left, right) if left <= right else (point, "", "")
