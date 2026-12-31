"""Compare equal-count enrollment and two-view geometry on untouched probes."""

from collections import defaultdict

import numpy as np

from .score import require


def unit(x):
    d = np.linalg.norm(x, axis=-1, keepdims=True)
    require((d > 1e-10).all(), "Degenerate vector")
    return x / d


def arcs(q, u, v):
    """Cosine to the closest point on each short unit-sphere arc, including its ends."""
    left, right = q @ u.T, q @ v.T
    c = np.clip((u * v).sum(1), -1, 1)
    require(np.all(c > -1 + 1e-10), "Antipodal endpoints")
    # The projection is inside the positive cone iff both coefficients are positive.
    inside = (left - c * right > 0) & (right - c * left > 0) & (c < 1 - 1e-12)
    norm = np.sqrt(
        np.maximum(0, (left**2 + right**2 - 2 * left * right * c) / np.maximum(1 - c * c, 1e-12))
    )
    return np.where(inside, np.minimum(1, norm), np.maximum(left, right))


def affine(q, refs):
    """Negative squared distance to each affine span via centered projectors."""
    mu = refs.mean(1)
    a = refs - mu[:, None, :]
    gram = a @ a.swapaxes(1, 2)
    coeff = np.linalg.pinv(gram, hermitian=True, rcond=1e-10)
    b = (q @ a.reshape(-1, q.shape[1]).T).reshape(len(q), len(a), -1) - (mu[:, None, :] * a).sum(2)
    error = np.sum(q * q, axis=1)[:, None] + (mu**2).sum(1) - 2 * (q @ mu.T)
    return np.minimum(np.einsum("qni,nij,qnj->qn", b, coeff, b) - error, 0)


def scores(q, refs):
    """First and second halves define the two view groups."""
    require(refs.shape[1] == 4, "Need exactly four references")
    u, v = unit(refs[:, :2].mean(1)), unit(refs[:, 2:].mean(1))
    a, b = unit(refs[:, [0, 2]].mean(1)), unit(refs[:, [1, 3]].mean(1))
    return {
        "mean": q @ unit(refs.mean(1)).T,
        "best": (q @ refs.reshape(-1, q.shape[1]).T).reshape(len(q), len(refs), 4).max(2),
        "affine": affine(q, refs),
        "best_center": np.maximum(q @ u.T, q @ v.T),
        "arc": arcs(q, u, v),
        "shuffled_arc": arcs(q, a, b),
    }


def matrices(z, groups):
    panels = []
    for people in groups:
        f = np.stack([x[:6] for x, _ in people])
        p = np.stack([x[:3] for _, x in people])
        q = np.concatenate((z[f[:, 0]], z[p[:, 0]]))
        n = len(f)
        panel = {}
        for roster, idx in (("FFFF", f[:, 1:5]), ("FFPP", np.column_stack((f[:, 1:3], p[:, 1:3])))):
            for method, matrix in scores(q, z[idx]).items():
                panel["front", roster, method] = matrix[:n]
                panel["profile", roster, method] = matrix[n:]
        panels.append(panel)
    return panels


def negatives(a):
    require(
        a.ndim == 2 and a.shape[0] == a.shape[1] and len(a) > 1 and np.isfinite(a).all(),
        "Invalid scores",
    )
    return a[~np.eye(len(a), dtype=bool)]


def first_cut(other):
    values = np.concatenate(other)
    k = len(values) // 100
    return float(np.nextafter(-np.partition(-values, k)[k], np.inf))


def decisions(panels):
    """Estimate cutoffs on other folds. Also test a frozen all-frontal cutoff."""
    require(
        len(panels) == 10 and all(p.keys() == panels[0].keys() for p in panels), "Incomplete panels"
    )
    rows = []
    for key in panels[0]:
        probe, roster, method = key
        scores = [p[key] for p in panels]
        negs = [negatives(a) for a in scores]
        default = [negatives(p[probe, "FFFF", method]) for p in panels]
        for i, (matrix, imp) in enumerate(zip(scores, negs, strict=True)):
            n = len(matrix)
            cutoff = first_cut(negs[:i] + negs[i + 1 :])
            frozen = first_cut(default[:i] + default[i + 1 :])
            genuine = matrix.diagonal()
            ref = panels[i][probe, "FFFF", method]
            top = matrix.max(1)
            ties = (matrix == top[:, None]).sum(1)
            rank1 = (genuine == top) / ties
            rival = np.where(np.eye(n, dtype=bool), -np.inf, matrix).max(1)
            tp = genuine >= cutoff
            before = ref.diagonal() >= frozen
            rows.append(
                {
                    "fold": i + 1,
                    "probe": probe,
                    "roster": roster,
                    "method": method,
                    "people": n,
                    "impostors": len(imp),
                    "threshold": cutoff,
                    "frozen_threshold": frozen,
                    "correct": float(rank1.sum()),
                    "true_accepts": int(tp.sum()),
                    "false_accepts": int((imp >= cutoff).sum()),
                    "frozen_true": int((genuine >= frozen).sum()),
                    "frozen_false": int((imp >= frozen).sum()),
                    "gains": int((tp & ~before).sum()),
                    "losses": int((~tp & before).sum()),
                    "margin": float((genuine - rival).mean()),
                    "genuine_mean": float(genuine.mean()),
                    "impostor_mean": float(imp.mean()),
                }
            )
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["probe"], row["roster"], row["method"]].append(row)
    out = []
    for (probe, roster, method), part in groups.items():
        require(sorted(r["fold"] for r in part) == list(range(1, 11)), "Incomplete results")
        counts = {
            k: sum(r[k] for r in part)
            for k in (
                "people",
                "impostors",
                "correct",
                "true_accepts",
                "false_accepts",
                "frozen_true",
                "frozen_false",
                "gains",
                "losses",
            )
        }
        p, n = counts["people"], counts["impostors"]
        out.append(
            {
                "probe": probe,
                "roster": roster,
                "method": method,
                **counts,
                "rank1": counts["correct"] / p,
                "tar": counts["true_accepts"] / p,
                "far": counts["false_accepts"] / n,
                "frozen_tar": counts["frozen_true"] / p,
                "frozen_far": counts["frozen_false"] / n,
                "margin": sum(r["margin"] * r["people"] for r in part) / p,
            }
        )
    return out
