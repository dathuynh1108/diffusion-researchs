"""Part 4 only. Does symmetric routing still help without other query images?"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .connectivity import K, edges
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS
from .connectivity_swap import rotate
from .path_audit import POOLS, StratifiedRates, basis, unit
from .routing import cutoff, decision, support
from .routing_replication import matched_accept
from .score import require

METHODS = ("cosine", "centroid", "h3_sym", "h3_static")


def scores(query, reference, k=K):
    links, graph, _ = edges(query, reference, k)
    d = links.sum(1)
    centroid = links @ reference
    out = {"cosine": query @ query.T, "centroid": unit(centroid @ centroid.T)}
    for key, include in (("h3_sym", True), ("h3_static", False)):
        b, s = basis(links, graph, include)
        out[key] = (b @ s @ b.T) * np.sqrt(np.outer(d, d))
    return out


def counts(values, labels, eligible, thresholds):
    diff = labels[:, None] != labels
    same = ~diff & ~np.eye(len(labels), dtype=bool)
    routed = eligible[:, None] & eligible[None, :]
    direct = values["cosine"] >= thresholds["cosine"]
    for key in METHODS:
        fixed = decision(eligible, values[key] >= thresholds[key], direct, same, diff, True)
        if key == "cosine":
            fixed["using_gallery_genuine"] = fixed["using_gallery_impostor"] = 0
            matched = direct
        else:
            matched = matched_accept(values[key], routed, direct, diff)
        false_accepts = int((matched & diff).sum())
        require(false_accepts <= int((direct & diff).sum()), "Exceeded cosine budget")
        yield {
            "method": key,
            "passes": int(eligible.sum()),
            "endpoints": len(labels),
            **fixed,
            "matched_true_accepts": int((matched & same).sum()),
            "matched_false_accepts": false_accepts,
        }


def measure(views, external):
    rng = np.random.default_rng(PANEL_SEED)
    panels, donors = [rng.permutation(2000).reshape(PANELS, 80) for _ in range(2)]
    labels = np.repeat(np.arange(80), 12)
    checks = StratifiedRates(METHODS)
    support_negatives = []
    rows = []

    def flat(x):
        return x.reshape(-1, 512).astype(np.float64)

    for i, (people, donor, other) in enumerate(zip(panels, donors, rotate(panels), strict=True)):
        q = flat(views[people, :12])
        covered = flat(views[people, 12:])
        unrelated = flat(external[donor])
        if i < CALIBRATION:
            checks.add(i, scores(q, covered), labels)
            support_negatives.append(support(q, unrelated))
            continue
        if i == CALIBRATION:
            thresholds = checks.thresholds()
            negatives = np.concatenate(support_negatives)
            gate = cutoff(negatives)
        galleries = {
            "covered": covered,
            "half": flat(views[np.r_[people[:40], other[40:]], 12:]),
            "external": unrelated,
        }
        for pool in POOLS:
            r = galleries[pool]
            eligible = support(q, r) >= gate
            for row in counts(scores(q, r), labels, eligible, thresholds):
                rows.append({"panel": i + 1, "pool": pool, **row})
        print(f"Part 4 panel {i + 1}/{PANELS}", flush=True)

    for pool in POOLS:
        for key in METHODS:
            group = [r for r in rows if r["pool"] == pool and r["method"] == key]
            totals = {
                field: sum(r[field] for r in group)
                for field in group[0]
                if field not in {"panel", "pool", "method"}
            }
            rows.append({"panel": "all", "pool": pool, "method": key, **totals})
    for r in rows:
        r.update(
            gate=gate,
            threshold=thresholds[r["method"]],
            calibration_passes=int((negatives >= gate).sum()),
            calibration_size=len(negatives),
            tar=r["accepted_genuine"] / r["genuine"],
            far=r["accepted_impostor"] / r["impostor"],
            matched_tar=r["matched_true_accepts"] / r["genuine"],
            matched_far=r["matched_false_accepts"] / r["impostor"],
        )
    return rows


def verify(rows, discovery):
    """Require exact counts and allow only float64 rounding in cutoffs."""
    with discovery.open(encoding="utf-8") as f:
        expected = {
            (r["pool"], r["method"]): r
            for r in csv.DictReader(f)
            if r["method"] == "cosine" or r["routed"] == "True"
        }
    checked = set()
    for row in rows:
        if row["panel"] != "all" or row["method"] == "h3_static":
            continue
        key = row["pool"], row["method"]
        for field, value in expected[key].items():
            if field in {"gate", "threshold", "tar", "far"}:
                ok = np.isclose(float(value), row[field], rtol=1e-12, atol=0)
            elif field in {"pool", "method", "routed"}:
                continue
            else:
                ok = int(value) == row[field]
            require(ok, f"Discovery mismatch for {key}, {field}")
        checked.add(key)
    require(len(checked) == 3 * len(POOLS), "Incomplete discovery coverage")


def run(root, discovery, output):
    if output.exists():
        raise FileExistsError(output)
    _, data = load(root)
    rows = measure(*data)
    verify(rows, discovery)
    _write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument(
        "--discovery", type=Path, default=Path("face/reviews/routing/discovery.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("face/reviews/routing/static.csv"))
    run(**vars(parser.parse_args()))
