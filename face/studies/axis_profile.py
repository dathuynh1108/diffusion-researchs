"""Post-hoc attribution of the CFP profile tail under a fixed two-image score."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .axis_cfp import matrices
from .connectivity_eval import _write
from .local_cfp import DENOMINATORS, boundary, roster
from .pose_data import features, load
from .pose_templates import unit
from .score import require

N = 447
SPLIT = 215
METHODS = ("mean", "mean_c", "full")


def operating_points(matrix, denominator, split=None):
    """Fit on all impostors for the ROC or only the other people for transfer."""
    n = len(matrix)
    valid = np.ones((n, n), bool)
    cut = np.empty(n)
    if split is None:
        np.fill_diagonal(valid, False)
        cut[:] = boundary(matrix[valid], int(valid.sum()) // denominator)
    else:
        first = np.arange(n) < split
        valid = first[:, None] == first
        np.fill_diagonal(valid, False)
        for test in (first, ~first):
            train = matrix[valid & ~test[:, None]]
            cut[test] = boundary(train, len(train) // denominator)
    accepted = (matrix > cut[:, None]) & valid
    if split is None:
        require(accepted.sum() == valid.sum() // denominator, "Tied ROC budget")
    return cut, matrix.diagonal() > cut, accepted, valid


def transitions(before, after, full):
    """Freeze the spread cutoff for a counterfactual, then account for the new cutoff."""
    cut, ta, fa, mask = before
    new_cut, tb, fb, _ = after
    held = full > cut[:, None]
    require(np.all(new_cut >= cut), "Adding a squared term lowered its boundary")
    require(np.all(held.diagonal() >= ta) and np.all(held.diagonal() >= tb), "Bad nesting")
    return {
        "spread_cut": float(cut.mean()),
        "full_cut": float(new_cut.mean()),
        "cut_lift": float((new_cut - cut).mean()),
        "spread_ta": int(ta.sum()),
        "spread_fa": int(fa.sum()),
        "old_cut_ta": int(held.diagonal().sum()),
        "old_cut_fa": int((held & mask).sum()),
        "full_ta": int(tb.sum()),
        "full_fa": int(fb.sum()),
        "fixed": int((tb & ~ta).sum()),
        "lost": int((ta & ~tb).sum()),
        "new_fa": int((fb & ~fa).sum()),
        "removed_fa": int((fa & ~fb).sum()),
        "genuine": len(ta),
        "impostors": int(mask.sum()),
    }


def near_cut(spread, d, before, after):
    """Select on the original score alone, before observing the squared bonus."""
    cut, _, _, negatives = before
    after_cut = after[0]
    margin = spread - cut[:, None]
    band = abs(margin) <= 0.01
    for kind, eligible in (
        ("genuine", np.eye(len(cut), dtype=bool)),
        ("impostor", negatives),
    ):
        use = eligible & band
        delta = d[use] ** 2
        yield {
            "kind": kind,
            "count": len(delta),
            "spread_margin_sum": float(margin[use].sum()),
            "bonus_sum": float(delta.sum()),
            "beats_cut_lift": int((delta > (after_cut - cut)[np.nonzero(use)[0]]).sum()),
            "profile_closer": int((d[use] < 0).sum()),
        }


def concentration(events):
    """Summarize counts per person or pair without exporting any indices."""
    x = np.sort(np.asarray(events).ravel())[::-1]
    total = int(x.sum())
    return {
        "events": total,
        "distinct": int(np.count_nonzero(x)),
        "max": int(x.max()),
        "top5": int(x[:5].sum()),
        "top10": int(x[:10].sum()),
        "repeated": int(x[x > 1].sum()),
    }


def exclusions(incident, lost):
    """Adversarial sensitivity sets. Rows and columns of the same people leave jointly."""
    n = len(incident)
    masks = np.vstack((np.zeros((1, n), bool), np.eye(n, dtype=bool)))
    names = ["none"] + ["any_one"] * n
    for kind, counts in (("full_fa", incident), ("lost", lost)):
        order = np.argsort(-counts, kind="stable")
        for k in (1, 5, 10):
            mask = np.zeros(n, dtype=bool)
            mask[order[:k]] = True
            masks = np.vstack((masks, mask))
            names.append(f"top{k}_{kind}")
    return names, masks


def deletion_hits(matrix, removed, denominator):
    """Exact ROC refits after each deletion. Stop once every boundary is identified."""
    n = len(matrix)
    sizes = n - removed.sum(1)
    require(np.all(sizes >= 2), "Too few remaining components")
    budgets = sizes * (sizes - 1) // denominator
    neg = matrix.copy()
    np.fill_diagonal(neg, -np.inf)
    take = min(128, neg.size)
    while True:
        flat = np.argpartition(-neg.ravel(), take - 1)[:take]
        order = flat[np.argsort(-neg.ravel()[flat])]
        left, right = np.divmod(order, n)
        usable = (left != right) & ~removed[:, left] & ~removed[:, right]
        if np.all(usable.sum(1) > budgets):
            break
        require(take < neg.size, "Failed to find the boundary")
        take = min(2 * take, neg.size)
    index = np.argmax(usable.cumsum(1) > budgets[:, None], axis=1)
    thresholds = neg.ravel()[order[index]]
    counts = ((neg.ravel()[order] > thresholds[:, None]) & usable).sum(1)
    require(np.array_equal(counts, budgets), "Unmatched deletion budget")
    return ((matrix.diagonal() > thresholds[:, None]) & ~removed).sum(1)


def deletion_summary(draws, fa, lost):
    """Use the same strict budget for all full and reduced rosters in this panel."""
    names, removed = exclusions(fa.sum(0) + fa.sum(1), lost)
    sizes = len(fa) - removed.sum(1)
    require(np.all(sizes * (sizes - 1) // 10_000 == 19), "Changed strict budget")
    totals = {
        key: np.stack([deletion_hits(row[key], removed, 10_000) for row in draws])
        for key in METHODS
    }
    for comparator in ("mean", "mean_c"):
        differences = totals["full"] - totals[comparator]
        for name in dict.fromkeys(names):
            select = np.array(names) == name
            change = differences[:, select]
            net = change.sum(0)
            yield {
                "control": comparator,
                "exclusion": name,
                "scenarios": int(select.sum()),
                "people_left": int(sizes[select][0]),
                "false_accepts": 19,
                "net_min": int(net.min()),
                "net_max": int(net.max()),
                "negative_scenarios": int((net < 0).sum()),
                "losing_draws_min": int((change < 0).sum(0).min()),
                "losing_draws_max": int((change < 0).sum(0).max()),
            }


def event_rows(samples):
    for (target, event), chunks in samples.items():
        joined = np.concatenate(chunks)
        if not len(joined):
            continue
        d2, closer_p, spread, enrollment = joined.T
        yield {
            "target_far": target,
            "event": event,
            "count": len(d2),
            "d2_mean": float(d2.mean()),
            "d2_median": float(np.median(d2)),
            "d2_p90": float(np.quantile(d2, 0.9)),
            "profile_closer_fraction": float(closer_p.mean()),
            "spread_mean": float(spread.mean()),
            "enrollment_cosine_mean": float(enrollment.mean()),
        }


def run(output):
    if output.exists():
        raise FileExistsError(output)
    info, _, _, groups = load()
    z = unit(features("MBF", info).astype(float))
    require(
        sum(map(len, groups[:5])) == SPLIT and sum(map(len, groups)) == N,
        "Changed split",
    )
    tables = defaultdict(list)
    by_event = defaultdict(list)
    exposure = defaultdict(lambda: np.zeros(N, np.int64))
    pair_counts = defaultdict(lambda: np.zeros((N, N), np.int64))
    draws = []
    for draw in range(1, 21):
        probes, refs, _, _ = roster(groups, draw)
        q, f, p = z[probes[:, 1]], z[refs[:, 0]], z[refs[:, 1]]
        scores = matrices(q, f, p)
        scores = {key: scores[key] for key in METHODS}
        draws.append(scores)
        spread, full = scores["mean_c"], scores["full"]
        d = q @ unit(f - p).T
        d2 = d**2
        require(np.allclose(full - spread, d2, atol=1e-13), "Score identity failed")
        c = np.broadcast_to((f * p).sum(1), d.shape)
        pos = np.eye(N, dtype=bool)
        for denom in DENOMINATORS:
            target = 1 / denom
            for mode, split in (("roc", None), ("cross", SPLIT)):
                points = {k: operating_points(s, denom, split) for k, s in scores.items()}
                _, tm, fm, _ = points["mean"]
                _, ta, fa, _ = points["mean_c"]
                _, tb, fb, _ = points["full"]
                tables["draws"].append(
                    {
                        "draw": draw,
                        "target_far": target,
                        "mode": mode,
                        "mean_ta": int(tm.sum()),
                        "mean_fa": int(fm.sum()),
                        **transitions(points["mean_c"], points["full"], full),
                    }
                )
                if mode != "roc":
                    for row in near_cut(spread, d, points["mean_c"], points["full"]):
                        tables["bands"].append({"draw": draw, "target_far": target, **row})
                    continue
                for method, (_, accepted, false, _) in points.items():
                    exposure[target, method + "_misses"] += ~accepted
                    pair_counts[target, method + "_fa"] += false
                exposure[target, "lost"] += ta & ~tb
                exposure[target, "fixed"] += tb & ~ta
                pair_counts[target, "new_fa"] += fb & ~fa
                for key, mask in (
                    ("genuine", pos),
                    ("impostor", ~pos),
                    ("spread_fa", fa),
                    ("full_fa", fb),
                    ("entered", fb & ~fa),
                    ("displaced", fa & ~fb),
                    ("lost", pos & (ta & ~tb)),
                    ("fixed", pos & (tb & ~ta)),
                ):
                    by_event[target, key].append(
                        np.column_stack((d2[mask], d[mask] < 0, spread[mask], c[mask]))
                    )
    for (target, key), matrix in pair_counts.items():
        exposure[target, key + "_probe"] = matrix.sum(1)
        exposure[target, key + "_enrollment"] = matrix.sum(0)
        exposure[target, key + "_ordered_pair"] = matrix
    tables["concentration"] = [
        {"target_far": target, "event": key, **concentration(x)}
        for (target, key), x in exposure.items()
    ]
    tables["events"] = list(event_rows(by_event))
    tables["deletion"] = list(
        deletion_summary(draws, pair_counts[0.0001, "full_fa"], exposure[0.0001, "lost"])
    )
    output.mkdir(parents=True)
    for key, rows in tables.items():
        _write(output / (key + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/robust/profile"))
    run(**vars(parser.parse_args()))
