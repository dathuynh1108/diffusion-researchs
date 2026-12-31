"""Exploratory gallery jackknife on fixed near ties in the part-5 CPU cache."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .connectivity import edges, matched
from .connectivity_eval import _write
from .routing_replication import SEED, read_data
from .score import read, require

TRIPLE_SEED = 5704
VIEWS_HASH = "6d3d56044973d49607dbe60134f64f2849ed21760240702a1c937eca203d7619"


def sample_triples(query, rng):
    """One uniformly sampled nearest near tie per eligible anchor identity."""
    labels = np.repeat(np.arange(80), 12)
    triples = matched(query @ query.T, labels)["nearest"].T
    owners = labels[triples[:, 0]]
    return np.stack([triples[rng.choice(np.flatnonzero(owners == i))] for i in np.unique(owners)])


def galleries():
    """Keep 80 slots and swap each missing person for their paired donor."""
    ids = np.arange(80)
    return {
        "covered": ids,
        "half": np.where(ids < 40, ids, ids + 80),
        "complement": np.where(ids >= 40, ids, ids + 80),
        "external": ids + 80,
    }


def _dot(rows):
    return (rows[:, :1] * rows[:, 1:]).sum(-1)


def _distance(rows, pi):
    return -(((rows[:, :1] - rows[:, 1:]) ** 2) / pi).sum(-1)


def pair_scores(query, ref, triples, k=30):
    """Compute only the needed query rows while keeping every graph state."""
    w, g, _ = edges(query, ref, k)
    centroid = w[triples] @ ref
    length = np.linalg.norm(centroid, axis=-1, keepdims=True)
    require(np.all(length > 0), "Undefined centroid")
    result = {"cosine": _dot(query[triples]), "centroid": _dot(centroid / length)}
    dq, dr = w.sum(1), w.sum(0) + g.sum(1)
    for alpha in (0, 1):
        u, v = (w, g) if not alpha else (w / np.outer(dq, dr), g / np.outer(dr, dr))
        q, r = u.sum(1), u.sum(0) + v.sum(1)
        volume = q.sum() + r.sum()
        # Propagate three starting rows per triple to *all* Q and R states.
        a = (u[triples] / q[triples, None]).reshape(-1, len(ref))
        q2 = (a @ (u.T / r[:, None])).reshape(-1, 3, len(query))
        r2 = (a @ (v / r[:, None])).reshape(-1, 3, len(ref))
        result[f"dd2_a{alpha}"] = _distance(q2, q / volume) + _distance(r2, r / volume)
        if not alpha:
            # H3(i,j) is the two-step R row at i dotted with W[j,:]/dr.
            h3 = r2 @ (u[triples] / r).transpose(0, 2, 1)
            result["sym_a0"] = np.sqrt(h3[:, 0, 1:] * h3[:, 1:, 0])
    return result


def jackknife(query, gallery, triples):
    """Leave out a different two-image filename block for every person at once."""
    draws = []
    for drop in (-1, 0, 1, 2, 3):
        keep = np.arange(8) // 2 != drop
        ref = gallery[:, keep].reshape(-1, query.shape[1])
        scores = pair_scores(query, ref, triples)
        draws.append({name: s[:, 0] - s[:, 1] for name, s in scores.items()})
    return {name: np.stack([d[name] for d in draws]) for name in draws[0]}


def selectors(margins):
    """Both decisions are invariant to swapping either candidate's role."""
    require(margins.shape[0] == 5 and np.isfinite(margins).all(), "Invalid jackknife margins")
    sign = np.sign(margins)
    stable = (sign[0] != 0) & (sign[1:] == sign[0]).all(0)
    order = np.argsort(-abs(margins[0]), kind="stable")
    margin = np.zeros_like(stable)
    margin[order[: stable.sum()]] = True
    return stable, margin


def counts(full, stable, margin):
    loss = (1 - np.sign(full)) / 2
    return {
        "n": len(loss),
        "ties": int((full == 0).sum()),
        "loss": float(loss.sum()),
        "stable": int(stable.sum()),
        "stable_loss": float(loss[stable].sum()),
        "margin": int(margin.sum()),
        "margin_loss": float(loss[margin].sum()),
        "overlap": int((stable & margin).sum()),
    }


def measure(views):
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    rng = np.random.default_rng(TRIPLE_SEED)
    rows = []
    for i, panel in enumerate(panels, 1):
        query = views[panel[:80], :12].reshape(960, -1).astype(np.float64)
        triples = sample_triples(query, rng)
        for gallery, ids in galleries().items():
            refs = views[panel[ids], 12:].astype(np.float64)
            for method, margins in jackknife(query, refs, triples).items():
                stable, confident = selectors(margins)
                full = margins[0]
                rows.append((i, gallery, method, counts(full, stable, confident)))
                # Only the retrospective audit sees the candidates' coverage.
                if gallery in ("half", "complement"):
                    covered = np.isin(triples[:, 1:] // 12, ids)
                    strata = 2 * covered[:, 0].astype(int) + covered[:, 1]
                    for j, label in enumerate(("neither", "impostor", "genuine", "both")):
                        m = strata == j
                        group = counts(full[m], stable[m], confident[m])
                        rows.append((i, "mixed_" + label, method, group))
        print(f"Stability panel {i}/10", flush=True)
    return rows


def aggregate(rows):
    """Pool counts, keeping both complementary half galleries in their panel."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for panel, pool, method, values in rows:
        for key, value in values.items():
            groups[pool, method][panel][key] += value
    summary, panels = [], []
    for (pool, method), by_panel in groups.items():
        meta = {"gallery": pool, "method": method}
        for i, values in by_panel.items():
            panels.append({**meta, "panel": i, **values})
        total = {k: sum(x[k] for x in by_panel.values()) for k in next(iter(by_panel.values()))}
        n, keep, top = total["n"], total["stable"], total["margin"]
        loss, accepted, other = total["loss"], total["stable_loss"], total["margin_loss"]
        if not pool.startswith("mixed_"):
            require(all(x["stable"] == x["margin"] for x in by_panel.values()), "Unequal budgets")
        summary.append(
            {
                **meta,
                **total,
                "error": loss / n if n else None,
                "retention": keep / n if n else None,
                "stable_error": accepted / keep if keep else None,
                "unstable_error": (loss - accepted) / (n - keep) if n > keep else None,
                "margin_error": other / top if top else None,
            }
        )
    return summary, panels


def run(root, cutoffs, output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    views, _ = read_data(root, cutoffs)
    require(read(root / "metadata.json")["sha256"] == VIEWS_HASH, "Expected frozen CPU cache")
    summary, panels = aggregate(measure(views))
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "summary.csv", summary)
    _write(output / "panels.csv", panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-review-v1/routing_data"))
    p.add_argument(
        "--cutoffs", type=Path, default=Path("face/reviews/intervention/paths/rates.csv")
    )
    p.add_argument("--output", type=Path, required=True)
    run(**vars(p.parse_args()))
