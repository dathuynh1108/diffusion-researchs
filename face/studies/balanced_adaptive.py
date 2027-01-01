"""Select one WCCN alpha per known genuine-pair mix on validation only.

Log-TAR differences and intervals are fractions, conditional on the selected
alphas and four seeds. The simultaneous band covers only the six named mixes.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import balanced_scores as bs
from . import balanced_study, balanced_wccn, image_train, image_verify, metric_study


def _validation(path):
    """Recover each pair of validation endpoints and verify the four-seed mean."""
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["seed"], float(row["alpha"]))
            if key in rows:
                raise ValueError("Duplicate validation score")
            rows[key] = np.array([float(row["log_same"]), float(row["log_cross"])])
    alphas = balanced_wccn.ALPHAS
    seeds = [str(s) for s in image_train.SEEDS]
    if set(rows) != {(s, a) for s in [*seeds, "mean"] for a in alphas}:
        raise ValueError("Missing or unexpected validation scores")
    means = {}
    for alpha in alphas:
        values = np.stack([rows[s, alpha] for s in seeds])
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError("Invalid validation log-TAR")
        means[alpha] = values.mean(0)
        if not np.allclose(means[alpha], rows["mean", alpha], rtol=0, atol=1e-12):
            raise ValueError("Mismatched validation mean")
    return means


def select(means):
    return {
        p: max(means, key=lambda a: (bs.mix(means[a], p), -a))
        for p in balanced_study.MIXES
    }


def _compare(chosen, validation, graph, controls):
    """Average paired seed differences within each owner draw, then form bands."""
    rows, effects = [], []
    for p, alpha in chosen.items():
        left = bs.mix(graph.swapaxes(0, 1), p)
        right = bs.mix(controls[alpha].swapaxes(0, 1), p)
        paired = left - right
        draws = paired.mean(0)
        effects.append(draws)
        estimate = bs.mix(validation["graph"] - validation[alpha], p)
        use_graph = estimate > 0
        rows.append(
            {
                "p": p,
                "alpha": alpha,
                "val_delta": estimate,
                "select": "graph" if use_graph else "wccn",
                "graph_log_tar": left[:, 0].mean(),
                "wccn_log_tar": right[:, 0].mean(),
                "delta": draws[0],
                **balanced_study._interval(draws),
                "positive": int((paired[:, 0] > 0).sum()),
                "loss": max(0, -draws[0] if use_graph else draws[0]),
                "reps": len(draws) - 1,
            }
        )
    radius = bs.radius(np.stack(effects))
    for row in rows:
        row.update(sim_lo=row["delta"] - radius, sim_hi=row["delta"] + radius)
    return rows


def run(original: Path, work: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    validation = _validation(work / "wccn" / "val.csv")
    chosen = select(validation)
    selected = sorted(set(chosen.values()))
    print("Selected by mix", chosen, flush=True)
    v, t = image_verify._draws(1000, 1000, 1000, 7845, 8)
    graph_val, plans = [], []
    replay = {a: [] for a in selected}
    for seed in image_train.SEEDS:
        path, heads = balanced_wccn._inputs(original, work, seed)
        val = balanced_wccn._split(path, "val")
        graph = CompactHead.load(work / "score-a0" / f"{seed}-graph.npz")
        methods = {"graph": graph, **{a: heads[a] for a in selected}}
        cuts = {}
        for name, head in methods.items():
            result = bs.measure(head.encode(val), v)
            cuts[name] = result["threshold"]
            points = graph_val if name == "graph" else replay[name]
            points.append(result["log"][:, 0])
        plans.append((path, methods, cuts))
    for alpha in selected:
        if not np.allclose(
            np.mean(replay[alpha], axis=0), validation[alpha], rtol=0, atol=1e-12
        ):
            raise ArithmeticError("Selected WCCN does not reproduce validation")
    validation["graph"] = np.mean(graph_val, axis=0)
    graph_test = []
    controls = {a: [] for a in selected}
    for path, methods, cuts in plans:
        test = balanced_wccn._split(path, "test")
        for name, head in methods.items():
            destination = graph_test if name == "graph" else controls[name]
            destination.append(bs.measure(head.encode(test), t, cuts[name])["log"])
    scores = {a: np.stack(results) for a, results in controls.items()}
    rows = _compare(chosen, validation, np.stack(graph_test), scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
