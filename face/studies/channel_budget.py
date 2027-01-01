"""Post hoc MUCT checks at locked strengths with 30 versus 50 fit images per owner."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_study,
    pose_transfer,
    transfer_views,
)
from . import channel_conditions as prior
from . import channel_transfer as channel
from .quality_alignment import _unit

STRENGTH = 300
REPORT = prior.REPORT


def _all(train, extra, cal, test):
    """Replay the validation-locked five-view fit and both development cutoffs."""
    ((_, n, center, cov),) = (
        r for r in transfer_views._scatters(train, extra) if r[0] == "all"
    )
    if n != 50:
        raise ValueError("Expected 50 views per fit owner")
    head = pose_transfer.head(cov, center, STRENGTH)
    scores = camera_scores._scores(head.encode(_unit(cal)))
    area, cut, strict = channel.calibrate(scores)
    return camera_scores._scores(head.encode(_unit(test))), {
        "strength": STRENGTH,
        "val_log_tar": area,
        "cut": cut,
        "strict": strict,
    }


def _replays(runs, seed):
    ix, cal, test = channel.split("muct")
    ref = prior.row(REPORT / "layers/audit.csv", panel="muct", seed=seed)
    if image_train.sha(runs / f"quality/layers/muct-{seed}.npz") != ref["features"]:
        raise ValueError("Unexpected layer cache")
    z, u = channel.features(runs, "muct", seed)
    orig = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
    extra = transfer_views._read(runs / f"quality/views/{seed}.npz")
    for x, y in ((z[:, 0], orig), (z[ix, 1], extra["flip"]), (z[ix, 2], extra["zoom"])):
        if np.linalg.norm(x - y.reshape(x.shape), axis=-1).max() > 1e-3:
            raise ValueError("Inconsistent MUCT image order")
    for method in channel.PRIMARY:
        x, expected, info = prior.replay(runs, seed, method, z, u)
        yield method, channel.pairs(x, channel.layout("muct", None)[2]), info, expected
    scores, info = _all(orig[ix], extra, orig[cal], orig[test])
    expected = prior.row(
        REPORT / "views/validation.csv", seed=seed, method="all", strength=STRENGTH
    )
    yield (
        "all",
        scores,
        info,
        {"val_log_tar": expected["log_tar"], "strength": expected["strength"]},
    )


def _effects(samples):
    for lhs, rhs in (("channel", "all"), ("channel", "matched"), ("all", "matched")):
        diff = np.asarray(samples[lhs]) - np.asarray(samples[rhs])
        yield {
            "lhs": lhs,
            "rhs": rhs,
            "positive_seeds": int((diff[:, 0, 0] > 0).sum()),
            **channel.summary(diff.mean(axis=0)),
        }


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    locked = prior.row(REPORT / "views/best.csv", method="all")
    prior.verify(locked, {"strength": STRENGTH, "fit_views_per_owner": 50})
    _, cal, test = channel.split("muct")
    weights = camera_scores._draws(len(cal), len(test), 2000, 8103, 5)[1]
    samples = defaultdict(list)
    points = []
    for seed in image_train.SEEDS:
        for method, scores, info, expected in _replays(runs, seed):
            values = channel.measure(scores, weights, info["cut"], info["strict"])
            samples[method].append(values)
            point = {**info, **dict(zip(channel.MEASURES, values[:, 0], strict=True))}
            error = prior.verify(
                expected, {k: v for k, v in point.items() if k in expected}
            )
            points.append(
                {"seed": seed, "method": method, **point, "replay_error": error}
            )
    summary = []
    for method, draws in samples.items():
        rates = channel.summary(np.mean(draws, axis=0))
        if method in channel.PRIMARY:
            prior.verify(
                prior.row(REPORT / "muct/scores.csv", group="main", method=method),
                rates,
            )
        else:
            val = np.mean(
                [row["val_log_tar"] for row in points if row["method"] == "all"]
            )
            prior.verify(locked, {"log_tar": val})
        summary.append(
            {
                "method": method,
                "fit_views_per_owner": 50 if method == "all" else 30,
                "draws": len(weights) - 1,
                **rates,
            }
        )
    out.mkdir(parents=True)
    for name, rows in (
        ("points", points),
        ("scores", summary),
        ("effects", list(_effects(samples))),
    ):
        metric_study._save(out / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
