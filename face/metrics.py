"""Exhaustive, image-pair cosine verification. Only aggregate results leave this module."""

from bisect import bisect_left
from dataclasses import dataclass
from math import floor, inf, nextafter

import numpy as np
from torch import Tensor


@dataclass
class _Pairs:
    identities: int
    genuine: np.ndarray  # Scores in ascending order, followed by their identity indices.
    same_id: np.ndarray
    impostor: np.ndarray
    left_id: np.ndarray
    right_id: np.ndarray


def _roc(scores, same):
    """Interpolate EER on the full tie-grouped ROC, then retain a compact curve."""
    positives = int(same.sum())
    negatives = len(same) - positives
    if not positives or not negatives:
        raise ValueError("verification requires both genuine and impostor pairs")

    # Each cut rejects scores[:cut]. Never split a tied group of scores.
    cuts = np.r_[0, np.flatnonzero(scores[:-1] != scores[1:]) + 1, len(scores)]
    false_rejects = np.r_[0, same.cumsum()][cuts]
    far = 1.0 - (cuts - false_rejects) / negatives
    frr = false_rejects / positives
    eer = float(np.interp(0.0, frr - far, far))

    # Sample more densely at low FAR. Always include accept-all and reject-all.
    offsets = np.geomspace(1, len(cuts), min(len(cuts), 128))
    keep = np.unique(np.rint(offsets).astype(int) - 1)
    roc = []
    for k in len(cuts) - 1 - keep:
        cut = cuts[k]
        threshold = float(scores[cut]) if cut < len(scores) else nextafter(float(scores[-1]), inf)
        roc.append({"threshold": threshold, "far": float(far[k]), "tar": float(1 - frr[k])})
    return eer, roc


def _score(split, max_pairs):
    embeddings, labels = split
    if embeddings.ndim != 2 or labels.shape != (len(embeddings),):
        raise ValueError("expected embeddings [N, D] and labels [N]")
    n = len(labels)
    pairs = n * (n - 1) // 2
    if pairs > max_pairs:
        raise ValueError(f"{pairs} pairs exceed max_pairs={max_pairs} for this split")
    if not embeddings.is_floating_point() or labels.is_floating_point() or labels.is_complex():
        raise ValueError("expected floating-point embeddings and integer labels")
    x = embeddings.detach().cpu().double().numpy()
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("embeddings must be finite and nonzero")
    x = x / norms
    ids, index = np.unique(labels.detach().cpu().numpy(), return_inverse=True)
    index = index.astype(np.int32)
    i, j = np.triu_indices(n, k=1)
    cosine = (x @ x.T)[i, j].clip(-1, 1)
    left, right = index[i], index[j]
    del i, j
    order = cosine.argsort()
    scores, left, right = cosine[order], left[order], right[order]
    del cosine, order
    same = left == right
    eer, roc = _roc(scores, same)
    p = _Pairs(len(ids), scores[same], left[same], scores[~same], left[~same], right[~same])
    summary = {
        "identities": p.identities,
        "images": n,
        "genuine_pairs": len(p.genuine),
        "impostor_pairs": len(p.impostor),
        "eer": eer,
        "roc": roc,
        "genuine_cosine": {
            "p01": float(np.quantile(p.genuine, 0.01)),
            "p50": float(np.quantile(p.genuine, 0.5)),
        },
        "impostor_cosine": {
            "p99": float(np.quantile(p.impostor, 0.99)),
            "p999": float(np.quantile(p.impostor, 0.999)),
            "max": float(p.impostor[-1]),
        },
    }
    return p, summary


def _rates(p, targets, thresholds=None, rng=None):
    """Return thresholds and acceptance counts. Cumulative counts include a leading 0."""
    if rng is None:
        pos = range(len(p.genuine) + 1)
        neg = range(len(p.impostor) + 1)
    else:
        draws = rng.integers(p.identities, size=p.identities)
        w = np.bincount(draws, minlength=p.identities)
        pos = np.r_[0, w[p.same_id].cumsum()]
        neg = np.r_[0, (w[p.left_id] * w[p.right_id]).cumsum()]
    n_pos, n_neg = int(pos[-1]), int(neg[-1])
    if not n_pos or not n_neg:
        return None  # A bootstrap draw can contain just one identity.

    if thresholds is None:
        thresholds = []
        for target in targets:
            # For score >= threshold, reject the entire boundary tie if necessary.
            required_rejections = n_neg - floor(target * n_neg)
            boundary = bisect_left(neg, required_rejections) - 1
            thresholds.append(nextafter(float(p.impostor[boundary]), inf))
    results = []
    for threshold in thresholds:
        ta = n_pos - int(pos[p.genuine.searchsorted(threshold)])
        fa = n_neg - int(neg[p.impostor.searchsorted(threshold)])
        results.append(
            {
                "true_accepts": ta,
                "false_accepts": fa,
                "tar": ta / n_pos,
                "far": fa / n_neg,
            }
        )
    return thresholds, results


def _bootstrap(splits, points, draws, seed):
    """Resample identities independently per split. Recalibrate on each val draw."""
    rng = np.random.default_rng(seed)
    targets = [point["target_far"] for point in points]
    samples = []
    for _ in range(draws):
        val = _rates(splits["val"], targets, rng=rng)
        test = None
        if "test" in splits:
            # Consume a test draw even on an invalid val draw for paired comparisons.
            test = _rates(splits["test"], targets, val[0] if val else [], rng=rng)
        if val is None or ("test" in splits and test is None):
            continue
        samples.append(
            [
                [[row["tar"], row["far"]] for row in split[1]]
                for split in (val, test)
                if split is not None
            ]
        )
    if len(samples) >= 2:
        limits = np.quantile(samples, [0.025, 0.975], axis=0)
        for s, name in enumerate(splits):
            for i, point in enumerate(points):
                point[name]["tar_ci95"] = limits[:, s, i, 0].tolist()
                point[name]["far_ci95"] = limits[:, s, i, 1].tolist()
    return {
        "method": "identity_percentile_recalibrated",
        "seed": seed,
        "draws": draws,
        "valid_draws": len(samples),
    }


def _balanced_accuracy(splits):
    """Maximize validation (TAR + 1 - FAR) / 2. Resolve ties conservatively."""
    val = splits["val"]
    # With a >= decision rule the highest cutoff for each nonzero true-accept
    # count is a genuine score. Also consider rejecting the entire split.
    reject = nextafter(float(max(val.genuine[-1], val.impostor[-1])), inf)
    candidates = np.r_[val.genuine, reject]
    pos, neg = len(val.genuine), len(val.impostor)
    accepted = pos - val.genuine.searchsorted(candidates)
    rejected = val.impostor.searchsorted(candidates)
    # Integer objective avoids rounding errors when two cutoffs tie.
    score = accepted.astype(np.int64) * neg + rejected.astype(np.int64) * pos
    threshold = float(candidates[-1 - score[::-1].argmax()])
    result = {"threshold": threshold}
    for name, pairs in splits.items():
        _, (rates,) = _rates(pairs, None, [threshold])
        rates["accuracy"] = (rates["tar"] + 1.0 - rates["far"]) / 2.0
        result[name] = rates
    return result


def verify(
    val: tuple[Tensor, Tensor],
    test: tuple[Tensor, Tensor] | None = None,
    *,
    fars=(1e-3, 1e-4, 1e-5, 1e-6),
    bootstrap=0,
    seed=0,
    max_pairs=5_000_000,
    min_false_accepts=10,
    balanced=False,
) -> dict:
    """Calibrate on val only. Caller must ensure identity-disjoint splits.

    The expected false accept count is a reporting floor, not evidence that
    pairs are independent. Bootstrap intervals describe identity variation
    conditional on the trained encoder and the images available per identity.
    """
    fars = tuple(float(f) for f in fars)
    if not fars or not all(0 < f < 1 for f in fars):
        raise ValueError("fars must be nonempty and lie strictly between 0 and 1")
    if bootstrap < 0 or max_pairs < 1 or min_false_accepts < 1:
        raise ValueError("require bootstrap >= 0, max_pairs >= 1, min_false_accepts >= 1")
    splits, report = {}, {}
    splits["val"], report["val"] = _score(val, max_pairs)
    if test is not None:
        if val[0].shape[1] != test[0].shape[1]:
            raise ValueError("validation and test embedding dimensions differ")
        splits["test"], report["test"] = _score(test, max_pairs)
    if balanced:
        report["balanced_accuracy"] = _balanced_accuracy(splits)

    points, supported = [], []
    for target in fars:
        missing = [
            name for name, p in splits.items() if target * len(p.impostor) < min_false_accepts
        ]
        point = {"target_far": target, "supported": not missing}
        if missing:
            point["reason"] = (
                f"expected false accepts below {min_false_accepts} on {', '.join(missing)}"
            )
        else:
            supported.append(point)
        points.append(point)
    report["operating_points"] = points
    if supported:
        targets = [point["target_far"] for point in supported]
        thresholds, rates = _rates(splits["val"], targets)
        for point, threshold, rate in zip(supported, thresholds, rates, strict=True):
            point.update(threshold=threshold, val=rate)
        if test is not None:
            _, rates = _rates(splits["test"], targets, thresholds)
            for point, rate in zip(supported, rates, strict=True):
                point["test"] = rate
        if bootstrap:
            report["bootstrap"] = _bootstrap(splits, supported, bootstrap, seed)
    return report
