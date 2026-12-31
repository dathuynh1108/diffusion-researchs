"""Paired CFP verification with fold-local calibration and cross-protocol cutoffs."""

import numpy as np

PROTOCOLS = ("cfp_ff", "cfp_fp")
PREFIXES = ("", "far01_", "transfer_")


def _cutoffs(scores, genuine):
    """Fit on nine folds. All decisions accept cosine >= threshold."""
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    # Relative to rejecting all, every accepted genuine adds one correct
    # decision and every accepted impostor removes one. Keep ties together.
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    gains = np.cumsum(np.where(genuine[order], 1, -1))[ends]
    # Descending order selects the most restrictive tied optimum.
    best = np.argmax(np.r_[0, gains])
    if best == 0:
        threshold = np.nextafter(sorted_scores[0], np.inf)
    else:
        last = ends[best - 1]
        threshold = sorted_scores[last]
        if last + 1 < len(sorted_scores):
            excluded = sorted_scores[last + 1]
            # A midpoint can round down onto the excluded value.
            threshold = max((threshold + excluded) / 2, np.nextafter(excluded, np.inf))
    impostors = sorted_scores[~genuine[order]]
    first_excluded = impostors[len(impostors) // 100]
    return threshold, np.nextafter(first_excluded, np.inf)


def _evaluate(score, genuine, cutoff, prefix):
    accepted = score >= cutoff
    tp = int((genuine & accepted).sum())
    fp = int((~genuine & accepted).sum())
    return {
        prefix + "threshold": float(cutoff),
        prefix + "true_accepts": tp,
        prefix + "false_accepts": fp,
        prefix + "accuracy": float(np.mean(accepted == genuine)),
        prefix + "tar": float(tp / genuine.sum()),
        prefix + "far": float(fp / (~genuine).sum()),
    }


def measure(z, pairs, y):
    """Evaluate the ten supplied folds in each protocol using zero-based image indices."""
    z = np.asarray(z, dtype=np.float64)
    pairs, y = np.asarray(pairs), np.asarray(y)
    if (
        z.ndim != 2
        or not z.size
        or not np.isfinite(z).all()
        or not np.allclose(np.linalg.norm(z, axis=1), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected finite unit embeddings")
    if y.shape != (2, 10, 700) or y.dtype != np.bool_ or not np.all(y.sum(axis=2) == 350):
        raise ValueError("Each protocol must have ten folds of 350 genuine and 350 impostor pairs")
    if (
        pairs.shape != (*y.shape, 2)
        or not np.issubdtype(pairs.dtype, np.integer)
        or np.any(pairs < 0)
        or np.any(pairs >= len(z))
        or np.any((pairs[..., 0] == pairs[..., 1]) & ~y)
    ):
        raise ValueError("Expected valid image indices and no impostor self-pairs")
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    scores = np.empty(y.shape)
    for index in np.ndindex(scores.shape[:2]):
        i, j = pairs[index].T
        scores[index] = np.einsum("ij,ij->i", z[i], z[j]).clip(-1, 1)

    cuts = np.empty((2, 10, 2))
    for i, fold in np.ndindex(cuts.shape[:2]):
        train = np.arange(10) != fold
        cuts[i, fold] = _cutoffs(scores[i, train].ravel(), y[i, train].ravel())

    rows = []
    for i, fold in np.ndindex(cuts.shape[:2]):
        score, genuine = scores[i, fold], y[i, fold]
        row = {
            "protocol": PROTOCOLS[i],
            "fold": fold + 1,
            "genuine": int(genuine.sum()),
            "impostors": int((~genuine).sum()),
            "genuine_median": float(np.median(score[genuine])),
            "impostor_median": float(np.median(score[~genuine])),
        }
        thresholds = (*cuts[i, fold], cuts[1 - i, fold, 0])
        for prefix, cutoff in zip(PREFIXES, thresholds, strict=True):
            row.update(_evaluate(score, genuine, cutoff, prefix))
        # Preserve the supplied protocol. Audit unique non-self pairs at unchanged cutoffs.
        a = np.sort(pairs[i, fold], axis=1)
        unique = np.unique(a, axis=0, return_index=True)[1]
        idx = unique[a[unique, 0] != a[unique, 1]]
        row["self_pairs"] = int((a[:, 0] == a[:, 1]).sum())
        row["unique_pairs"] = len(idx)
        row["unique_correct"] = int(((score[idx] >= thresholds[0]) == genuine[idx]).sum())
        rows.append(row)
    return rows


def summarize(rows):
    """Average fold rates, thresholds and medians. Sum decisions. SD is descriptive."""
    rows = list(rows)
    if len(rows) != 20:
        raise ValueError("Expected twenty fold records")
    counts = {"genuine", "impostors", "self_pairs", "unique_pairs", "unique_correct"} | {
        prefix + field for prefix in PREFIXES for field in ("true_accepts", "false_accepts")
    }
    results = []
    for protocol in PROTOCOLS:
        group = [row for row in rows if row["protocol"] == protocol]
        if sorted(row["fold"] for row in group) != list(range(1, 11)):
            raise ValueError("Expected ten distinct folds per protocol")
        row = {"protocol": protocol, "folds": len(group)}
        for key in group[0]:
            if key not in ("protocol", "fold"):
                values = [record[key] for record in group]
                row[key] = sum(values) if key in counts else float(np.mean(values))
                if key.endswith("accuracy"):
                    row[key + "_sd"] = float(np.std(values, ddof=1))
        row["unique_accuracy"] = (
            row["unique_correct"] / row["unique_pairs"] if row["unique_pairs"] else None
        )
        results.append(row)
    return results
