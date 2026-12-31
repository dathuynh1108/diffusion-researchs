"""Repeated enrollment sampling. All outputs aggregate over the same eligible test labels."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .connectivity_eval import _write
from .local_panel import load
from .motion_data import MIN_SCORE
from .score import require

SEED = 16841
DRAWS = 20
DENOMINATORS = (10_000, 1_000)


def cohort(geometry):
    confidence, offset = geometry[..., 0], geometry[..., 1]
    valid = confidence >= MIN_SCORE
    low = np.where(valid[:, 0], offset[:, 0], np.inf).min(1)
    high = np.where(valid[:, 0], offset[:, 0], -np.inf).max(1)
    keep = (low < high) & valid[:, 1].any(1)
    require(keep.sum() >= 2, "Too few eligible identities")
    available = valid[keep, 1]
    angle = abs(offset[keep, 1])
    return keep, {
        "turned": np.where(available, angle, -np.inf).argmax(1),
        "first": available.argmax(1),
        "front": np.where(available, angle, np.inf).argmin(1),
    }


def _span(angle, valid):
    # First minimum and last maximum keep the photos distinct even after a tie.
    low = np.where(valid, angle, np.inf).argmin(1)
    high = angle.shape[1] - 1 - np.where(valid, angle, -np.inf)[:, ::-1].argmax(1)
    return np.column_stack((low, high))


def enrollments(geometry, draws=DRAWS):
    """Randomize valid A photos independently by person and draw, never using B."""
    confidence, angle = geometry[..., 0], geometry[..., 1]
    valid = confidence >= MIN_SCORE
    require((valid.sum(1) >= 2).all(), "Need two valid A images per person")
    span = _span(angle, valid)
    yield 0, "span8", span
    yield 0, "first2", np.argsort(~valid, axis=1, kind="stable")[:, :2]

    # Match unordered pairs of detector-confidence bins. Include the original
    # pair so that no participant is excluded for lack of an alternative.
    bins = np.minimum(np.floor(confidence * 20).astype(int), 19)
    candidates = np.column_stack(np.triu_indices(valid.shape[1], 1))
    target = np.sort(np.take_along_axis(bins, span, 1), axis=1)
    allowed = valid[:, candidates].all(-1)
    allowed &= (np.sort(bins[:, candidates], axis=2) == target[:, None, :]).all(-1)
    require(allowed.any(1).all(), "Missing confidence control")
    rng = np.random.default_rng(SEED)
    for draw in range(1, draws + 1):
        # The first two of a random valid ordering are a uniform unordered pair.
        keys = np.where(valid, rng.random(valid.shape), np.inf)
        order = np.argsort(keys, axis=1)
        yield draw, "random2", order[:, :2]
        subset = np.zeros_like(valid)
        np.put_along_axis(subset, order[:, :4], True, axis=1)
        yield draw, "span4", _span(angle, valid & subset)
        slot = np.where(allowed, rng.random(allowed.shape), np.inf).argmin(1)
        yield draw, "confidence2", candidates[slot]


def measure(enrollment, probe, denominators=DENOMINATORS):
    """Return private decisions at both ROC budgets. Export aggregate counts only."""
    n = len(probe)
    scores = probe @ enrollment.T
    genuine = scores.diagonal().clone()
    scores.fill_diagonal_(-torch.inf)
    budgets = [n * (n - 1) // d for d in denominators]
    top = torch.topk(scores.flatten(), max(budgets) + 1).values
    best = scores.amax(dim=1)
    require(torch.isfinite(best).all() and torch.isfinite(genuine).all(), "Non-finite score")
    require((best != genuine).all(), "Rank-one tie requires a tie policy")
    hits = int((genuine > best).sum())
    result = {}
    for denominator, budget in zip(denominators, budgets, strict=True):
        boundary = top[budget]
        result[denominator] = {
            "mask": (genuine > boundary).cpu().numpy(),
            "fa": int((top > boundary).sum()),
            "cut": float(boundary),
            "rank1_hits": hits,
        }
    return result


def contrast(base, other):
    """The direction throughout is full span minus control."""
    a, b = base["mask"], other["mask"]
    return {
        "queries": len(a),
        "span_ta": int(a.sum()),
        "control_ta": int(b.sum()),
        "gain": int((a & ~b).sum()),
        "harm": int((b & ~a).sum()),
        "net": int(a.sum() - b.sum()),
        **{
            f"{tag}_{key}": row[key]
            for tag, row in (("span", base), ("control", other))
            for key in ("fa", "cut", "rank1_hits")
        },
    }


def summary(records):
    groups = defaultdict(list)
    keys = ("model", "probe", "control", "target_far")
    for row in records:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in groups.items():
        net = np.array([r["net"] for r in group])
        yield {
            **dict(zip(keys, key, strict=True)),
            "queries": group[0]["queries"],
            "span_ta": group[0]["span_ta"],
            "span_fa": group[0]["span_fa"],
            "draws": len(net),
            "positive": int((net > 0).sum()),
            "zero": int((net == 0).sum()),
            "negative": int((net < 0).sum()),
            "min_net": net.min(),
            "max_net": net.max(),
            **{
                f"mean_{k}": np.mean([r[k] for r in group])
                for k in ("control_ta", "control_fa", "gain", "harm", "net")
            },
        }


@torch.inference_mode()
def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(3)
    _, geom, features = load()
    keep, probes = cohort(geom)
    print(f"Eligible labels {keep.sum()}/{len(keep)}", flush=True)
    a = geom[keep, 0]
    plan = list(enrollments(a))
    geometry, records = [], []
    for draw, name, ix in plan:
        selected = a[np.arange(len(a))[:, None], ix]
        original = np.sort(plan[0][-1], axis=1)
        geometry.append(
            {
                "draw": draw,
                "method": name,
                "queries": len(a),
                "same_pair_as_span": int((np.sort(ix, axis=1) == original).all(1).sum()),
                "mean_span": float(np.ptp(selected[:, :, 1], axis=1).mean()),
                "mean_confidence": float(selected[:, :, 0].mean()),
            }
        )

    for model in ("mbf", "a0"):
        z = torch.as_tensor(features[model][keep], device=device, dtype=torch.float64)
        z = torch.nn.functional.normalize(z, dim=-1)
        rows = torch.arange(len(z), device=device)
        query = {
            key: z[rows, 1, torch.as_tensor(ix, device=device)]
            for key, ix in probes.items()
            if model == "mbf" or key == "turned"
        }
        reference = {}
        for draw, name, ix in plan:
            template = z[rows[:, None], 0, torch.as_tensor(ix, device=device)].sum(1)
            norm = template.norm(dim=1, keepdim=True)
            require((norm > 1e-10).all(), "Degenerate template")
            for probe, vectors in query.items():
                measured = measure(template / norm, vectors)
                if name == "span8":
                    reference[probe] = measured
                    continue
                for d, result in measured.items():
                    records.append(
                        {
                            "model": model,
                            "probe": probe,
                            "control": name,
                            "draw": draw,
                            "target_far": 1 / d,
                            **contrast(reference[probe][d], result),
                        }
                    )
        for r in summary(row for row in records if row["model"] == model):
            if r["target_far"] == 0.0001:
                print(r, flush=True)
        del z, query
    output.mkdir(parents=True)
    _write(output / "draws.csv", records)
    _write(output / "enrollment.csv", geometry)
    _write(output / "summary.csv", list(summary(records)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/face-local-v1/draws"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(parser.parse_args()))
