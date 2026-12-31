"""Matched reference replacement with density-corrected paths and diffusion distances."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .connectivity import TEMPERATURE, K
from .connectivity_eval import _write
from .routing_replication import SEED, read_data
from .support_swap import STATES, count_effects, table, triples_by_anchor

ALPHAS = ((0.0, "0"), (0.5, "05"), (1.0, "1"))


def _edges(cache, keep, n, k):
    """Select the same k neighbors as a physically reduced gallery for each swap."""
    values, indices = cache[None].masked_fill(~keep[:, None, :], -torch.inf).topk(k + 1, dim=2)
    tied = values[:, :, k - 1] == values[:, :, k]
    if tied[:, :n].any() or (tied[:, n:] & keep).any():
        raise ValueError("Resolve a boundary tie before ranking")
    weights = cache.new_zeros((len(keep), *cache.shape))
    weights.scatter_(2, indices[:, :, :k], (values[:, :, :k] / TEMPERATURE).exp())
    graph = weights[:, n:]
    graph.masked_fill_(~keep[:, :, None], 0)
    return weights[:, :n], torch.maximum(graph, graph.transpose(1, 2))


def _distance(rows, degrees):
    return ((rows[:, :1] - rows[:, 1:]).square() / degrees[:, None, :]).sum(2)


def score(query, refs, cache, triples, keep, k=K, *, decompose=False):
    """Propagate three starts over every active query and reference state.

    For a raw degree d let f = d**(-alpha), z = K f. The corrected kernel
    diag(f) K diag(f) has degree f*z and transition diag(1/z) K diag(f).
    Zero-mass inactive references use dummy divisors of one.
    """
    w, g = _edges(cache, keep, len(query), k)
    batch = torch.arange(len(keep), device=query.device)[:, None]
    nearest = w[batch, triples]
    center = F.normalize(nearest @ refs, dim=2)
    q = query[triples]
    result = {
        "cosine": (q[:, :1] * q[:, 1:]).sum(2),
        "centroid": (center[:, :1] * center[:, 1:]).sum(2),
    }
    raw_q = w.sum(2)
    raw_r = (g.sum(2) + w.sum(1)).masked_fill(~keep, 1)
    wt = w.transpose(1, 2)
    for alpha, tag in ALPHAS:
        u, v = raw_q.pow(-alpha), raw_r.pow(-alpha)
        zq = (w @ v.unsqueeze(-1)).squeeze(-1)
        zr = (wt @ u.unsqueeze(-1) + g @ v.unsqueeze(-1)).squeeze(-1)
        dq, dr = u * zq, v * zr
        volume = (dq.sum(1) + dr.sum(1))[:, None]
        zr = zr.masked_fill(~keep, 1)
        dr = dr.masked_fill(~keep, 1)

        # Full walks may revisit the endpoint pool at step two.
        r1 = nearest * v[:, None, :] / zq[batch, triples, None]
        from_r = r1 / zr[:, None, :]
        q2 = (from_r @ wt) * u[:, None, :]
        r2 = (from_r @ g) * v[:, None, :]
        from_r = r2 / zr[:, None, :]
        q3 = (from_r @ wt) * u[:, None, :]
        r3 = (from_r @ g + (q2 / zq[:, None, :]) @ w) * v[:, None, :]

        h3 = q3[batch, 0, triples[:, 1:]]
        d = dq[batch, triples]
        result[f"h3_a{tag}"] = h3
        result[f"sym_a{tag}"] = h3 * (d[:, :1] / d[:, 1:]).sqrt()
        result[f"dd1_a{tag}"] = -volume * _distance(r1, dr)
        for step, qrows, rrows in ((2, q2, r2), (3, q3, r3)):
            result[f"dd{step}_a{tag}"] = -volume * (_distance(qrows, dq) + _distance(rrows, dr))
        if decompose:
            if alpha == 0:
                h2 = q2[batch, 0, triples[:, 1:]]
                result["h2_sym"] = h2 * (d[:, :1] / d[:, 1:]).sqrt()
            # S_ij = sum_x P²_ix P²_jx / pi_x. Only the anchor self-term
            # cancels when comparing two candidates by negative distance.
            weighted = torch.cat((q2 / dq[:, None, :], r2 / dr[:, None, :]), dim=2)
            rows = torch.cat((q2, r2), dim=2)
            norms = (rows * weighted).sum(2) * volume
            cross = (rows[:, :1] * weighted[:, 1:]).sum(2) * volume
            result[f"cross_a{tag}"] = cross
            result[f"negative_norm_a{tag}"] = -norms[:, 1:]
            result[f"angular_a{tag}"] = cross / (norms[:, :1] * norms[:, 1:]).sqrt()
    return result


@torch.inference_mode()
def measure(views, device, *, decompose=False):
    rng = np.random.default_rng(SEED)
    panels = rng.permutation(1600).reshape(10, 160)
    records = []
    for panel, ids in enumerate(panels, 1):
        q = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        r = views[ids[:100], 12:].reshape(-1, 512).astype(np.float64)
        draws = triples_by_anchor(q, r, rng)
        query, refs = (torch.as_tensor(a, device=device) for a in (q, r))
        cache = table(query, refs)
        margins = {}
        for offset in range(0, len(draws), 2):
            ix, masks, _, _ = zip(*draws[offset : offset + 2], strict=True)
            triples = torch.as_tensor(np.repeat(np.stack(ix), len(STATES), axis=0), device=device)
            keep = torch.as_tensor(np.concatenate(masks), device=device)
            values = score(query, refs, cache, triples, keep, decompose=decompose)
            for key, value in values.items():
                gap = (value[:, 0] - value[:, 1]).reshape(-1, len(STATES))
                margins.setdefault(key, []).append(gap)
        for key, parts in margins.items():
            records.append(
                {
                    "panel": panel,
                    "method": key,
                    "triples": len(draws),
                    "mean_matched_gap": np.mean([d[2] for d in draws]),
                    "mean_random_gap": np.mean([d[3] for d in draws]),
                    **count_effects(torch.cat(parts).cpu().numpy()),
                }
            )
        print(f"Distance swaps {panel}/{len(panels)} on {len(draws)} triples", flush=True)
    return records


def run(root, cutoffs, output, device, *, decompose=False):
    if output is None:
        name = "swap_components.csv" if decompose else "swap.csv"
        output = Path("runs/face-distance-v1") / name
    if output.exists():
        raise FileExistsError(output)
    views, _ = read_data(root, cutoffs)
    rows = measure(views, device, decompose=decompose)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--root", type=Path, default=Path("runs/face-review-v1/routing_data"))
    parser.add_argument(
        "--cutoffs",
        type=Path,
        default=Path("face/reviews/intervention/paths/rates.csv"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--decompose", action="store_true", help="Include the two-step Gram components"
    )
    run(**vars(parser.parse_args()))
