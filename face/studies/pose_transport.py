"""Cross-fitted frontal-to-profile displacement on preassigned CFP components.

For each held-out person the frontal selector F4, verification gallery image F5
and probe P2 are separate from both displacement measurements A and B. Only the
replicate diagnostic gets any profile information about the gallery person.
Input groups must already be disjoint by person, with randomly ordered views.
"""

import numpy as np

K = 8
SEED = 9317
METHODS = ("raw", "mean", "radial", "neighbors", "shuffled", "replicate")


def _indices(groups, size):
    if len(groups) != 10 or any(len(fold) < 2 for fold in groups):
        raise ValueError("Expected ten folds with at least two people each")
    used, folds, front, profile = set(), [], [], []
    for fold, people in enumerate(groups, 1):
        for f, p in people:
            for views, count, out in ((f, 6, front), (p, 3, profile)):
                ids = np.asarray(views)
                if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < count:
                    raise ValueError("Need six frontal and three profile image indices per person")
                if ids.min() < 0 or ids.max() >= size:
                    raise ValueError("Image index out of bounds")
                if len(set(ids)) != len(ids) or used.intersection(ids):
                    raise ValueError("Repeated image index in or across components")
                used.update(ids)
                out.append(ids[:count])
            folds.append(fold)
    return np.array(folds), np.stack(front), np.stack(profile)


def _unit(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    if (length <= 1e-12).any():
        raise ValueError("Undefined direction for a zero vector")
    return x / length


def _comparison(query, gallery, prefix):
    """Mean over queries. A tied best candidate gets reciprocal tie credit."""
    score = _unit(query) @ _unit(gallery).T
    same = score.diagonal().copy()
    best = score.max(axis=1)
    rank1 = (same == best) / (score == best[:, None]).sum(axis=1)
    np.fill_diagonal(score, -np.inf)
    hardest = score.max(axis=1)
    other = score[np.isfinite(score)].mean()
    return {
        prefix + "_match": float(same.mean()),
        prefix + "_impostor": float(other),
        prefix + "_gap": float(same.mean() - other),
        prefix + "_hardest": float(hardest.mean()),
        prefix + "_margin": float((same - hardest).mean()),
        prefix + "_rank1": float(rank1.mean()),
    }


def _predict(train_f, displacement, selector, seed):
    """Use only other people's displacements. The held-out input is one frontal."""
    mean = displacement.mean(0)
    # Profile quality alone may cause shrinkage toward the population mean.
    # Fit that possibility with one common scalar and an intercept.
    x = train_f[:, 4]
    centered = x - x.mean(0)
    denom = np.sum(centered**2)
    beta = np.sum(centered * (displacement - mean)) / denom if denom else 0.0
    # Neither donor template view is used to estimate its own displacement.
    templates = _unit(train_f[:, 4:6].mean(1))
    neighbors = np.argsort(-(selector @ templates.T), axis=1, kind="stable")[:, :K]
    # A random cycle has no fixed points and preserves the donor distribution.
    order = np.random.default_rng(seed).permutation(len(train_f))
    mismatched = np.empty_like(displacement)
    mismatched[order] = displacement[np.roll(order, 1)]
    return {
        "raw": np.zeros_like(selector),
        "mean": np.broadcast_to(mean, selector.shape),
        "radial": mean + beta * (selector - x.mean(0)),
        "neighbors": displacement[neighbors].mean(1),
        "shuffled": mismatched[neighbors].mean(1),
    }


def measure(z, groups):
    """Return 60 aggregate rows, one per held-out fold and method.

    Residual cosine and rank compare predicted and observed shifts after
    subtracting the training mean. They are undefined for a zero residual.
    Probe rank is P2 against every F5 + predicted shift in the held-out fold.
    For 'replicate' alone the shift is A and the measurement target is B.
    """
    z = np.asarray(z, dtype=np.float64)
    if (
        z.ndim != 2
        or z.shape[1] != 512
        or not np.allclose(np.linalg.norm(z, axis=1), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected finite unit embeddings of shape [N, 512]")
    folds, fi, pi = _indices(groups, len(z))
    front, profile = z[fi], z[pi]
    a = profile[:, 0] - front[:, :2].mean(1)
    b = profile[:, 1] - front[:, 2:4].mean(1)
    displacement = (a + b) / 2
    rows = []
    for fold in range(1, 11):
        test = folds == fold
        pred = _predict(front[~test], displacement[~test], front[test, 4], SEED + fold)
        pred["replicate"] = a[test]
        for name, shift in pred.items():
            target = b[test] if name == "replicate" else displacement[test]
            scores = _comparison(profile[test, 2], front[test, 5] + shift, "probe")
            u, v = shift - pred["mean"], target - pred["mean"]
            residual = {key.replace("probe_", "residual_"): None for key in scores}
            if name not in ("mean", "raw") and _nonzero(u, v):
                residual = _comparison(u, v, "residual")
            rows.append(
                {
                    "fold": fold,
                    "method": name,
                    "people": int(test.sum()),
                    "train_people": int((~test).sum()),
                    "shift_norm": float(np.linalg.norm(shift, axis=1).mean()),
                    "shift_mse": float(np.sum((shift - target) ** 2, axis=1).mean()),
                    "shift_cosine": (
                        float((_unit(shift) * _unit(target)).sum(1).mean())
                        if _nonzero(shift, target)
                        else None
                    ),
                    **residual,
                    **scores,
                }
            )
    return rows


def _nonzero(*arrays):
    return all(np.all(np.linalg.norm(x, axis=1) > 1e-12) for x in arrays)


def summarize(rows):
    """Weight each person equally across folds. Keep missing directions undefined."""
    if len(rows) != 10 * len(METHODS):
        raise ValueError("Incomplete pose study")
    summary = []
    for method in METHODS:
        group = sorted((r for r in rows if r["method"] == method), key=lambda r: r["fold"])
        if [r["fold"] for r in group] != list(range(1, 11)):
            raise ValueError(f"Missing or duplicate fold for {method}")
        weights = [r["people"] for r in group]
        row = {"method": method, "people": sum(weights), "folds": len(group)}
        for key in group[0]:
            if key in ("method", "people", "train_people", "fold"):
                continue
            values = [r[key] for r in group]
            row[key] = None if None in values else float(np.average(values, weights=weights))
        summary.append(row)
    return summary
