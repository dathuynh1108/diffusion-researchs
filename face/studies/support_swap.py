"""Single-identity replacement test on archived embeddings. Exploratory, no training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .connectivity import TEMPERATURE, K, matched
from .connectivity_eval import _write, load

SEED = 9941
STATES = (
    "absent",
    "impostor",
    "sham_absent",
    "matched_absent",
    "genuine",
    "both",
    "sham_genuine",
    "matched_genuine",
)


def conditions(i, j, donors):
    """Keep all 78 other endpoint subjects. Fill two slots independently."""
    a, b, c, m = donors
    if not (
        0 <= i < 80
        and 0 <= j < 80
        and i != j
        and len(set(donors)) == 4
        and 80 <= min(donors) <= max(donors) < 100
    ):
        raise ValueError("Invalid swap")
    patterns = np.zeros((len(STATES), 100), dtype=bool)
    patterns[:, :80] = True
    patterns[:, [i, j]] = False
    for row, (left, right) in enumerate(
        ((a, b), (a, j), (a, c), (a, m), (i, b), (i, j), (i, c), (i, m))
    ):
        patterns[row, [left, right]] = True
    return np.repeat(patterns, 8, axis=1)


def triples_by_anchor(query, reference, rng):
    """One uniform draw per eligible anchor identity. No graph scores enter."""
    labels = np.repeat(np.arange(80), 12)
    triples = matched(query @ query.T, labels).get("nearest")
    if triples is None:
        raise ValueError("No eligible identity in this panel")
    draws = []
    for i in range(80):
        eligible = np.where(labels[triples[0]] == i)[0]
        if len(eligible):
            triple = triples[:, rng.choice(eligible)]
            j = labels[triple[2]]
            donors = rng.choice(np.arange(80, 100), 3, replace=False)
            pool = np.setdiff1d(np.arange(80, 100), donors)
            profile = (reference @ query[triple[0]]).reshape(100, 8).max(axis=1)
            diffs = np.abs(profile - profile[j])
            closest = pool[diffs[pool].argmin()]
            mask = conditions(i, j, (*donors, closest))
            draws.append((triple, mask, diffs[closest], diffs[donors[2]]))
    return draws


def table(query, refs):
    rr = refs @ refs.T
    rr.fill_diagonal_(-torch.inf)
    return torch.cat((query @ refs.T, rr))


def _unit(matrix):
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    return matrix / (diag[:, :, None] * diag[:, None, :]).sqrt()


def score(query, refs, cache, triples, keep, k=K):
    """Batched score from three endpoint indices with all query degrees intact.

    Unselected references have zero edges. Their dummy denominators are one.
    No identity labels enter this computation.
    """
    n = len(query)
    batch = torch.arange(len(keep), device=query.device)[:, None]
    values, indices = cache[None].masked_fill(~keep[:, None, :], -torch.inf).topk(k + 1, dim=2)
    tied = values[:, :, k - 1] == values[:, :, k]
    if tied[:, :n].any() or (tied[:, n:] & keep).any():
        raise ValueError("Resolve a boundary tie before ranking")
    links = torch.zeros_like(cache).expand(len(keep), -1, -1).clone()
    links.scatter_(2, indices[:, :, :k], (values[:, :, :k] / TEMPERATURE).exp())
    w = links[:, :n]
    g = links[:, n:] * keep[:, :, None]
    g = torch.maximum(g, g.transpose(1, 2))
    dr = (g.sum(2) + w.sum(1)).masked_fill(~keep, 1)
    nearest = w[batch, triples]
    d = nearest.sum(2)
    x = nearest / d[:, :, None] / dr.sqrt()[:, None, :]
    s = g / (dr[:, :, None] * dr[:, None, :]).sqrt()
    step = x @ s
    b3 = step @ x.transpose(1, 2)
    # Reference-only normalization prevents the other endpoints changing a score.
    static = g.sum(2).masked_fill(~keep, 1)
    path = nearest / static[:, None, :]
    inductive = (path @ g @ path.transpose(1, 2))[:, 0, 1:] / d[:, :1]
    centroids = F.normalize(nearest @ refs, dim=2)
    q = query[triples]
    direct = (q[:, :1] * q[:, 1:]).sum(2)
    density = values[batch, triples, :k].mean(2)
    v = {
        "cosine": direct,
        "candidate_density": -density[:, 1:],
        "local_scaling": 2 * direct - density[:, :1] - density[:, 1:],
        "centroid": (centroids[:, :1] * centroids[:, 1:]).sum(2),
        "h3": b3[:, 0, 1:] * d[:, 1:],
        "h3_sym": b3[:, 0, 1:] * (d[:, :1] * d[:, 1:]).sqrt(),
        "h3_flat": b3[:, 0, 1:],
        "static_h3": inductive,
        "static_flat": inductive / d[:, 1:],
        "h4_unit": _unit(step @ step.transpose(1, 2))[:, 0, 1:],
    }
    return v


def count_effects(values):
    """Keep correct-to-wrong and wrong-to-correct flips for real and sham swaps."""
    if values.ndim != 2 or values.shape[1] != len(STATES) or not np.isfinite(values).all():
        raise ValueError("Invalid score margins")
    credit = (1 + np.sign(values)) * 0.5
    result = {name: float(c.mean()) for name, c in zip(STATES, credit.T, strict=True)}
    for offset, prefix in ((0, "absent"), (4, "genuine")):
        base, real, sham, matched_sham = credit[:, offset : offset + 4].T
        for second, tag in ((real, "real"), (sham, "sham"), (matched_sham, "matched")):
            result[f"{prefix}_{tag}_lost"] = int(((base == 1) & (second == 0)).sum())
            result[f"{prefix}_{tag}_fixed"] = int(((base == 0) & (second == 1)).sum())
        result[f"{prefix}_excess_loss"] = float((sham - real).mean())
        result[f"{prefix}_matched_loss"] = float((matched_sham - real).mean())
    return result


@torch.inference_mode()
def evaluate_panels(views, device):
    if views.shape not in ((2000, 20, 512), (1000, 20, 512)):
        raise ValueError("Unexpected support draw")
    rng = np.random.default_rng(SEED)
    panels = rng.permutation(len(views)).reshape(-1, 100)
    records = []
    for i, ids in enumerate(panels, 1):
        q = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        draws = triples_by_anchor(q, views[ids, 12:].reshape(-1, 512).astype(np.float64), rng)
        query = torch.as_tensor(q, device=device)
        refs = torch.as_tensor(views[ids, 12:].reshape(-1, 512), device=device, dtype=torch.float64)
        cache = table(query, refs)
        margins = {}
        for offset in range(0, len(draws), 2):
            ix, masks, _, _ = zip(*draws[offset : offset + 2], strict=True)
            trip = torch.as_tensor(np.repeat(np.stack(ix), len(STATES), axis=0), device=device)
            keep = torch.as_tensor(np.concatenate(masks), device=device)
            for key, s in score(query, refs, cache, trip, keep).items():
                margins.setdefault(key, []).append(
                    (s[:, 0] - s[:, 1]).reshape(-1, len(STATES)).cpu().numpy()
                )
        for key, parts in margins.items():
            records.append(
                {
                    "panel": i,
                    "method": key,
                    "triples": len(draws),
                    "mean_matched_gap": np.mean([d[2] for d in draws]),
                    "mean_random_gap": np.mean([d[3] for d in draws]),
                    **count_effects(np.concatenate(parts)),
                }
            )
        print(f"Replacement panel {i}/{len(panels)}", flush=True)
    return records, panels


def run(root, output, device):
    if output.exists():
        raise FileExistsError(output)
    _, (views, _) = load(root)
    records, _ = evaluate_panels(views, device)
    output.parent.mkdir(exist_ok=True, parents=True)
    _write(output, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-review-v1/support.csv"))
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
