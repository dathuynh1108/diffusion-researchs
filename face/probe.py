"""Fixed held-out diagnostics. Never used for scoring or encoder updates."""

import random
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import Tensor

from .graph import first_exit, log_affinity, powers, transition


def _effective_rank(z: Tensor) -> float:
    """Entropy rank of the centered covariance, via the smaller Gram matrix."""
    centered = z - z.mean(dim=0)
    gram = centered @ centered.T if len(z) <= z.shape[1] else centered.T @ centered
    spectrum = torch.linalg.eigvalsh(gram).clamp_min(0)
    if spectrum.sum() <= torch.finfo(z.dtype).eps:
        return 0.0
    return float(torch.special.entr(spectrum / spectrum.sum()).sum().exp())


@torch.no_grad()
def probe(
    embeddings: Tensor,
    labels: Tensor,
    *,
    p: int,
    k: int,
    epsilon: float = 0.25,
    steps=(1, 2, 3, 4),
    seed: int = 101,
) -> dict:
    """Sample a repeatable P×K panel independent of the method and training seed.

    Prefer the requested K when at least two identities qualify. Otherwise use
    the largest feasible K. Report the actual panel size for each comparison.
    """
    if embeddings.ndim != 2 or labels.shape != (len(embeddings),):
        raise ValueError("Expected embeddings [N, D] and labels [N]")
    if min(p, k) < 2 or not steps or any(type(t) is not int or t < 1 for t in steps):
        raise ValueError("Probe requires P,K >= 2 and positive integer walk lengths")
    groups = defaultdict(list)
    for index, label in enumerate(labels.cpu().tolist()):
        groups[label].append(index)
    sizes = sorted(map(len, groups.values()), reverse=True)
    if len(sizes) < 2 or sizes[1] < 2:
        return {"skipped": "Need at least two identities with two images each"}
    k = min(k, sizes[1])
    eligible = [group for group in groups.values() if len(group) >= k]
    p = min(p, len(eligible))
    rng = random.Random(seed)
    indices = [i for group in rng.sample(eligible, p) for i in rng.sample(group, k)]
    z = embeddings[indices].cpu().double()
    if not torch.isfinite(z).all() or (z.norm(dim=1) == 0).any():
        raise ValueError("Probe embeddings must be finite and nonzero")

    # Keep the same no-self, alpha=0 student walk across all comparisons.
    px = transition(log_affinity(z, epsilon))
    y = labels[indices].cpu()
    same = y[:, None] == y[None, :]
    positive = same & ~torch.eye(len(z), dtype=torch.bool)
    exits = first_exit(px, same, steps)
    by_step = {}
    for t, walk in powers(px, steps).items():
        entropy = torch.special.entr(walk).sum(dim=1)
        by_step[str(t)] = {
            "leak": float(walk[~same].sum() / len(z)),
            "first_exit": float(exits[t].mean()),
            "self_mass": float(walk.diagonal().mean()),
            "nonself_positive": float(walk[positive].sum() / len(z)),
            "positive_coverage_1pct": float((walk[positive] >= 0.01).double().mean()),
            "effective_neighbors": float(entropy.exp().mean()),
        }
    return {
        "p": p,
        "k": k,
        "seed": seed,
        "epsilon": epsilon,
        "effective_rank": _effective_rank(F.normalize(z, dim=1)),
        "steps": by_step,
    }
