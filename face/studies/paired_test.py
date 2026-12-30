"""Paired test-set operating points for matched long and short training runs.

Rows must be in the same order across every encoder within a split. Draw zero
is the observed dataset. Other rows resample identities independently across
splits, sharing each pair of draws across every method and training seed.
"""

import numpy as np

FARS = (1e-3, 1e-4, 1e-5)
METHODS = ("A0", "A3", "A5v2", "A6", "A7")


def contrasts(panel):
    """Predefined comparisons restricted to the requested methods."""
    pairs = [(m, "A0") for m in METHODS if m != "A0"] + [("A5v2", "A3")]
    pairs.extend((m, "S" + m[1:]) for m in METHODS if m != "A5v2")
    return [(m, ref) for m, ref in pairs if m in panel and ref in panel]


def _array(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _split(labels):
    y = _array(labels)
    if y.ndim != 1:
        raise ValueError("Expected one-dimensional labels")
    ids, index, sizes = np.unique(y, return_inverse=True, return_counts=True)
    if len(ids) < 2 or sizes.max() < 2:
        raise ValueError("Each split must include both genuine and impostor pairs")
    # Masks are reused across all models. They never expose IDs in the result.
    upper = np.triu(np.ones((len(y), len(y)), dtype=bool), k=1)
    same = index[:, None] == index[None, :]
    genuine = np.nonzero(upper & same)
    return {
        "index": index,
        "sizes": sizes.astype(np.int64),
        "genuine": genuine,
        "mask": (~upper) | same,
    }


def _sample(sizes, rng):
    n = len(sizes)
    if rng is None:
        w = np.ones(n, dtype=np.int64)
    else:
        w = np.bincount(rng.integers(n, size=n), minlength=n).astype(np.int64)
    # A genuine pair carries w_i. An impostor pair carries w_i times w_j.
    positives = int(w @ (sizes * (sizes - 1) // 2))
    multiplicity = w * sizes
    negatives = int((multiplicity.sum() ** 2 - multiplicity @ multiplicity) // 2)
    return w, positives, negatives


def _paired_draws(val, test, draws, seed):
    if draws < 0:
        raise ValueError("draws must be nonnegative")
    rng = np.random.default_rng(seed)
    samples = []
    for d in range(draws + 1):
        # Consume both draws even if one contains only a single identity.
        v = _sample(val["sizes"], rng if d else None)
        t = _sample(test["sizes"], rng if d else None)
        if min(v[1], v[2], t[1], t[2]) > 0:
            samples.append((v, t))
    return samples


def _scores(z, split):
    x = _array(z).astype(np.float64, copy=False)
    if x.ndim != 2 or len(x) != len(split["index"]):
        raise ValueError("Embedding rows must correspond to the provided labels")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings must be finite and nonzero")
    x = x / norms
    scores = x @ x.T
    np.clip(scores, -1, 1, out=scores)
    # Smaller values now correspond to higher cosine similarity.
    scores *= -1
    genuine = scores[split["genuine"]]
    scores[split["mask"]] = np.inf
    return scores, genuine


def _sorted_pairs(scores, index, flat):
    flat = flat[np.argsort(scores.ravel()[flat])]
    i, j = np.divmod(flat, len(index))
    return scores.ravel()[flat], index[i], index[j]


def _calibrate(z, val, samples, targets):
    """Return the negated score of the first rejected validation impostor."""
    scores, _ = _scores(z, val)
    n = samples[0][0][2]
    take = min(n, max(128, int(2.5 * max(targets) * n) + 1))
    boundaries = np.empty((len(samples), len(targets)))
    length = 0
    for row, ((w, _, negatives), _) in enumerate(samples):
        allowed = np.floor(targets * negatives).astype(np.int64)
        while True:
            if length != take:
                flat = np.argpartition(scores, take - 1, axis=None)[:take].copy()
                tail, left, right = _sorted_pairs(scores, val["index"], flat)
                length = take
            mass = np.cumsum(w[left] * w[right])
            if mass[-1] > allowed.max():
                break
            # An omitted hard identity can leave too little mass in the
            # selected tail. Grow until the boundary is guaranteed exact.
            if take == n:
                raise RuntimeError("Inconsistent weighted validation pair counts")
            take = min(n, take * 2)
        boundaries[row] = tail[np.searchsorted(mass, allowed, side="right")]
    return boundaries


def _ranking(scores, genuine, n_neg, targets):
    """Describe the test ROC at fixed impostor budgets. Never used for calibration."""
    # Partition a disposable score matrix in place after primary rates are fixed.
    cuts = np.floor(targets * n_neg).astype(np.int64)
    flat = scores.ravel()
    flat.partition(cuts)
    points = []
    for target, cut in zip(targets, cuts, strict=True):
        # Ties at the first excluded score are all rejected.
        ta = int((genuine < flat[cut]).sum())
        fa = int((flat[:cut] < flat[cut]).sum())
        points.append(
            {
                "target_far": float(target),
                "tar": ta / len(genuine),
                "far": fa / n_neg,
                "true_accepts": ta,
                "false_accepts": fa,
            }
        )
    return points


def _test_rates(z, test, samples, boundaries, targets):
    """Apply the validation boundaries to an independently weighted test split."""
    scores, genuine = _scores(z, test)
    order = np.argsort(genuine)
    owner = test["index"][test["genuine"][0][order]]
    # Strictly above the boundary in cosine is equivalent to accepting
    # scores >= nextafter(boundary_cosine, +inf), including at a tie.
    pos_cuts = np.searchsorted(genuine[order], boundaries, side="left")
    # Use the union of all possible accepted test impostors, not a fixed top-k.
    flat = np.flatnonzero(scores < boundaries.max())
    tail, left, right = _sorted_pairs(scores, test["index"], flat)
    neg_cuts = np.searchsorted(tail, boundaries, side="left")
    del flat, tail

    # If the test distribution shifts sharply, many impostors may pass every
    # threshold. Aggregate this common prefix once by unordered identity pair.
    shared = int(neg_cuts.min())
    if shared:
        n = len(test["sizes"])
        high = np.maximum(left[:shared], right[:shared])
        low = np.minimum(left[:shared], right[:shared])
        counts = np.bincount(high * n + low)
        used = np.flatnonzero(counts)
        first, second = np.divmod(used, n)
        counts = counts[used]
        left, right = left[shared:], right[shared:]
        neg_cuts -= shared
    rates = np.empty((*boundaries.shape, 2))
    for row, (_, (w, positives, negatives)) in enumerate(samples):
        pos = np.cumsum(w[owner])
        neg = np.cumsum(w[left] * w[right])
        start = int(counts @ (w[first] * w[second])) if shared else 0
        rates[row, :, 0] = np.r_[0, pos][pos_cuts[row]] / positives
        rates[row, :, 1] = (start + np.r_[0, neg][neg_cuts[row]]) / negatives
    return rates, _ranking(scores, genuine, samples[0][1][2], targets)


def paired_test(embeddings, labels, draws=1000, seed=101, *, ranking=None):
    """Compare fixed training seeds. Deltas and CI endpoints are fractions.

    embeddings[(experiment, training_seed)] holds val and test CPU tensors
    or arrays. labels holds one vector per split. CIs describe uncertainty
    across sampled identities conditional on these trained models.
    """
    methods = list(dict.fromkeys(name for name, _ in embeddings))
    seeds = sorted({s for _, s in embeddings})
    if not seeds or set(embeddings) != {(name, s) for name in methods for s in seeds}:
        raise ValueError("Expected the same training seeds for all methods")
    val, test = _split(labels["val"]), _split(labels["test"])
    samples = _paired_draws(val, test, draws, seed)
    observed_val, observed_test = samples[0]
    smallest = min(observed_val[2], observed_test[2])
    targets = np.array([f for f in FARS if f * smallest >= 10])
    results = {}
    if len(targets):
        for method in methods:
            rows = []
            for s in seeds:
                data = embeddings[method, s]
                boundaries = _calibrate(data["val"], val, samples, targets)
                rates, diagnostic = _test_rates(data["test"], test, samples, boundaries, targets)
                rows.append(rates)
                if ranking is not None:
                    ranking[method, s] = diagnostic
            results[method] = np.stack(rows)

    def summarize_difference(paired):
        points = [{"target_far": f, "supported": f * smallest >= 10} for f in FARS]
        if len(targets):
            # Average within each shared draw first. Seeds are never resampled.
            delta = paired.mean(axis=0)
            for col, point in enumerate(p for p in points if p["supported"]):
                point["per_seed"] = {str(s): {} for s in seeds}
                for idx, rate in enumerate(("tar", "far")):
                    key = "delta_" + rate
                    point[key] = float(delta[0, col, idx])
                    point[key + "_ci95"] = (
                        np.quantile(delta[1:, col, idx], [0.025, 0.975]).tolist()
                        if len(samples) >= 3
                        else None
                    )
                    for pos, s in enumerate(seeds):
                        point["per_seed"][str(s)][key] = float(paired[pos, 0, col, idx])
        return points

    comparisons = {}
    interactions = {}
    for name, control in contrasts(methods):
        change = results[name] - results[control] if len(targets) else None
        comparisons[f"{name}_vs_{control}"] = summarize_difference(change)
        if name != "A0" and control.startswith("S") and {"A0", "S0"} <= set(methods):
            # Subtract each draw's own ArcFace schedule change before computing limits.
            difference = change - (results["A0"] - results["S0"]) if len(targets) else None
            interactions[name] = summarize_difference(difference)

    def summary(draw):
        return {
            "identities": len(draw[0]),
            "genuine_pairs": draw[1],
            "impostor_pairs": draw[2],
        }

    return {
        "method": "paired_test_identity_percentile_validation_recalibrated",
        "contrast": "first method minus second, averaged over matched fixed training seeds",
        "draws": int(draws),
        "valid_draws": len(samples) - 1,
        "seed": int(seed),
        "training_seeds": [int(s) for s in seeds],
        "val": summary(observed_val),
        "test": summary(observed_test),
        "comparisons": comparisons,
        "schedule_interactions": interactions,
        "interaction_note": "Change from epoch 30 to 77 minus the corresponding change for ArcFace.",
    }
