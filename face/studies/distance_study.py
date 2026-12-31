"""Frozen E3–E5 density, distance and gallery interventions on private embedding caches."""

import argparse
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from .connectivity import edges, matched
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS
from .connectivity_swap import crossover
from .diffusion_distance import full_scores
from .distance_static import static_scores
from .path_audit import StratifiedRates, basis, unit
from .routing import support
from .routing_replication import GATE, SEED, read_data
from .score import read, require

LABELS = np.repeat(np.arange(80), 12)
SAME = LABELS[:, None] == LABELS
POS = SAME & ~np.eye(len(LABELS), dtype=bool)
NEG = ~SAME
COVERAGE = {"covered": 80, "three_quarters": 60, "half": 40, "quarter": 20, "external": 0}


def scores(query, reference, k=30):
    w, g, _ = edges(query, reference, k)
    b, _ = basis(w, g, True)
    d = w.sum(1)
    centroid = w @ reference
    return {
        "cosine": query @ query.T,
        "centroid": unit(centroid @ centroid.T),
        "h2_sym": (b @ b.T) * np.sqrt(np.outer(d, d)),
        **full_scores(w, g),
        **static_scores(w, g),
    }


def galleries(block, people):
    """Hold endpoint order and donor slots fixed. Encode two half complements."""
    require(len(people) == 160 and len(np.unique(people)) == 160, "Invalid panel")
    for name, count in COVERAGE.items():
        idx = np.r_[people[:count], people[80 + count :]]
        r = block[idx, 12:].reshape(-1, 512).astype(np.float64)
        yield name, r
        if name == "half":
            alt = np.r_[people[40:80], people[120:]]
            yield "opposite", block[alt, 12:].reshape(-1, 512).astype(np.float64)
        if count in (80, 40, 0):
            yield name + "_four", r[::2]
            yield name + "_copies", np.repeat(r[::2], 2, axis=0)


def ranking(matrix, triples):
    anchor, genuine, impostor = triples
    delta = matrix[anchor, genuine] - matrix[anchor, impostor]
    wins = int((delta > 0).sum())
    ties = int((delta == 0).sum())
    return {
        "triples": len(delta),
        "wins": wins,
        "ties": ties,
        "rank": (wins + ties / 2) / len(delta),
    }


def calibration(views, legacy, scorer=scores):
    panels = np.random.default_rng(PANEL_SEED).permutation(2000).reshape(PANELS, 80)
    ranks = []
    for i, ids in enumerate(panels):
        q = views[ids, :12].reshape(-1, 512).astype(np.float64)
        r = views[ids, 12:].reshape(-1, 512).astype(np.float64)
        vals = scorer(q, r)
        triples = matched(vals["cosine"], LABELS)["nearest"]
        if i == 0:
            checks = StratifiedRates(tuple(vals))
        checks.add(i, vals, LABELS)
        for key, matrix in vals.items():
            ranks.append({"panel": i + 1, "method": key, **ranking(matrix, triples)})
        if (i + 1) % 5 == 0:
            print(f"Part 4: {i + 1}/{PANELS}", flush=True)
    thresholds = checks.thresholds()
    for key, prior in (
        ("cosine", "cosine"),
        ("centroid", "centroid"),
        ("h3_a0", "h3"),
        ("sym_a0", "h3_sym"),
    ):
        if key not in thresholds:
            continue
        require(abs(thresholds[key] - legacy[prior]) < 1e-12, "Calibration mismatch")
        thresholds[key] = legacy[prior]
    return thresholds, checks.results(), ranks


def matched_counts(genuine, impostor, budget, fallback):
    """Evaluation ROC only. Exclude the entire boundary tie. Inputs are 1D."""
    if not len(impostor):
        return fallback, 0
    if budget == len(impostor):
        return len(genuine), budget
    rank = len(impostor) - budget - 1
    boundary = np.partition(impostor, rank)[rank]
    return int((genuine > boundary).sum()), int((impostor > boundary).sum())


def counts(pos, neg, cutoff, dp, dn, rp, rn, *, direct=False):
    """Report deployed decisions and two separate ROC diagnostics at A0's budget."""
    p = pos >= cutoff
    n = neg >= cutoff
    fallback_ta = int((dp & ~rp).sum())
    fallback_fa = int((dn & ~rn).sum())
    ta, fa = matched_counts(pos, neg, int(dn.sum()), int(dp.sum()))
    rt, rf = matched_counts(pos[rp], neg[rn], int((dn & rn).sum()), int((dp & rp).sum()))
    if direct:
        # The direct decision defines the budget. Keep its original cutoff
        # even when a second cutoff would admit the same number of impostors.
        require(np.array_equal(p, dp) and np.array_equal(n, dn), "Changed direct threshold")
        ta, fa = int(dp.sum()), int(dn.sum())
        rt, rf = ta - fallback_ta, fa - fallback_fa
    return {
        "true_accepts": int(p.sum()),
        "false_accepts": int(n.sum()),
        "matched_true_accepts": ta,
        "matched_false_accepts": fa,
        "gate_true_accepts": fallback_ta + int((p & rp).sum()),
        "gate_false_accepts": fallback_fa + int((n & rn).sum()),
        "gate_matched_true_accepts": fallback_ta + rt,
        "gate_matched_false_accepts": fallback_fa + rf,
    }


def evaluate(views, thresholds, scorer=scores, pools=None, *, gate=GATE):
    if pools is not None and not {"half", "opposite"}.issubset(pools):
        raise ValueError("Include both complementary half galleries")
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    rows, swaps = [], []
    for idx, ids in enumerate(panels, 1):
        q = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        cos = q @ q.T
        triples = matched(cos, LABELS)["nearest"]
        direct = cos >= thresholds["cosine"]
        dp, dn = direct[POS], direct[NEG]
        for pool, reference in galleries(views, ids):
            if pools is not None and pool not in pools:
                continue
            vals = scorer(q, reference)
            if pool == "half":
                first = vals
            if pool == "opposite":
                for row in crossover(triples, LABELS < 40, first, vals):
                    swaps.append({"panel": idx, **row})
                del first
            passed = support(q, reference) >= gate
            route = passed[:, None] & passed[None, :]
            rp, rn = route[POS], route[NEG]
            base = {
                "panel": idx,
                "pool": pool,
                "passes": int(passed.sum()),
                "genuine": len(dp),
                "impostor": len(dn),
                "eligible_genuine": int(rp.sum()),
                "eligible_impostor": int(rn.sum()),
            }
            for key, matrix in vals.items():
                require(np.isfinite(matrix).all(), "Nonfinite scores")
                rows.append(
                    {
                        **base,
                        "method": key,
                        **ranking(matrix, triples),
                        **counts(
                            matrix[POS],
                            matrix[NEG],
                            thresholds[key],
                            dp,
                            dn,
                            rp,
                            rn,
                            direct=key == "cosine",
                        ),
                    }
                )
            del vals
        print(f"Evaluation panel {idx}/{len(panels)}", flush=True)
    return rows, swaps


def summary(rows):
    for pool, method in dict.fromkeys((r["pool"], r["method"]) for r in rows):
        group = [r for r in rows if (r["pool"], r["method"]) == (pool, method)]
        require([r["panel"] for r in group] == list(range(1, 11)), "Missing panel")
        totals = {
            k: sum(row[k] for row in group)
            for k in group[0]
            if k not in ("panel", "pool", "method", "rank")
        }
        out = {
            "pool": pool,
            "method": method,
            "rank": float(np.mean([r["rank"] for r in group])),
            **totals,
        }
        for prefix in ("", "matched_", "gate_", "gate_matched_"):
            out[prefix + "tar"] = totals[prefix + "true_accepts"] / totals["genuine"]
            out[prefix + "far"] = totals[prefix + "false_accepts"] / totals["impostor"]
        yield out


def run(root, cache, cutoffs, output, *, scorer=scores, pools=None):
    if output.exists():
        raise FileExistsError(output)
    meta, (original, _) = load(root)
    views, prev = read_data(cache, cutoffs)
    thresholds, rates, ranks = calibration(original, prev, scorer)
    output.mkdir(parents=True)
    _write(output / "calibration.csv", rates)
    _write(output / "screen.csv", ranks)
    rows, swaps = evaluate(views, thresholds, scorer, pools)
    _write(output / "panels.csv", rows)
    _write(output / "crossover.csv", swaps)
    _write(output / "summary.csv", list(summary(rows)))
    write_json(
        output / "metadata.json",
        {
            "gate": GATE,
            "thresholds": thresholds,
            "panel_seed": SEED,
            "calibration_seed": PANEL_SEED,
            "calibration_panels": CALIBRATION,
            "part4_sha256": meta["views"]["sha256"],
            "part5_sha256": read(cache / "metadata.json")["sha256"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "numpy": np.__version__,
        },
    )


def main(scorer=scores, *, name="grid", pools=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    p.add_argument("--cache", type=Path, default=Path("runs/face-review-v1/routing_data"))
    p.add_argument(
        "--cutoffs", type=Path, default=Path("face/reviews/intervention/paths/rates.csv")
    )
    p.add_argument("--output", type=Path, default=Path("runs/face-distance-v1") / name)
    run(**vars(p.parse_args()), scorer=scorer, pools=pools)


if __name__ == "__main__":
    main()
