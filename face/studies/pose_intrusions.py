"""Use a third set of images to name competitors, never to fit the metric.

For a fixed roster, ask whether the genuine image outscores all nominated
competitors in an endpoint comparison. Bootstrap queries, keeping the roster.
"""

import argparse
from pathlib import Path

import numpy as np

from . import image_train, metric_study, pose_transfer
from .quality_alignment import _unit


def competitors(middle, k=5):
    x = _unit(middle)
    n = len(x)
    if x.ndim != 3 or x.shape[1] != 5 or not 0 < k < n:
        raise ValueError("Expected 5 views and fewer competitors than people")
    eye = np.eye(n, dtype=bool)
    mean = _unit(x.mean(axis=1))
    z = mean @ mean.T
    z[eye] = -np.inf
    same_view = np.einsum("icd,jbd->ijcb", x, x).reshape(n, n, 25)
    same_view[eye] = -np.inf
    random = np.random.default_rng(7905).random((n, n))
    random[eye] = -np.inf
    for label, s in (
        ("mean", z[:, :, None]),
        ("view", same_view),
        ("random", random[:, :, None]),
    ):
        yield label, np.argsort(-s, axis=1, kind="stable")[:, :k]
    yield "all", None


def margins(scores, ix):
    genuine = np.diagonal(scores, axis1=0, axis2=1).T
    if ix is None:
        impostors = scores.copy()
        impostors[np.arange(len(scores)), np.arange(len(scores))] = -np.inf
    else:
        impostors = np.take_along_axis(scores, ix, axis=1)
    return genuine - impostors.max(axis=1)


def run(runs, out):
    points = []
    errors = {}
    for seed in image_train.SEEDS:
        (x, flip), fit, _, _, subset, (mid, _) = pose_transfer.inputs(runs, seed)
        ids = dict(competitors(mid[:, 0]))
        for name, head in pose_transfer.heads(x[fit], flip[fit], False):
            if name not in ("raw", "wccn", "augmented"):
                continue
            scores = pose_transfer.score_sets(head.encode(_unit(x[subset])), None)
            for source, ix in ids.items():
                m = margins(scores, ix)
                matched = np.eye(5, dtype=bool).ravel()
                for group, which in (
                    ("same", matched),
                    ("cross", ~matched),
                    ("all", slice(None)),
                ):
                    values = m[:, which]
                    err = (values <= 0).mean(axis=1)
                    errors.setdefault((name, source, group), []).append(err)
                    points.append(
                        {
                            "seed": seed,
                            "method": name,
                            "source": source,
                            "stratum": group,
                            "attempts": values.size,
                            "errors": (values <= 0).sum(),
                            "margin": values.mean(),
                        }
                    )
    w = (
        np.random.default_rng(7906).multinomial(100, np.full(100, 0.01), size=2000)
        / 100
    )
    effects = []
    gains = {}
    for (name, source, group), rates in errors.items():
        if name != "wccn":
            continue
        baseline = np.mean(rates, axis=0)
        new = np.mean(errors["augmented", source, group], axis=0)
        diff = baseline - new
        gains[source, group] = diff
        low, high = np.quantile(w @ diff, [0.025, 0.975])
        effects.append(
            {
                "source": source,
                "stratum": group,
                "wccn_error": baseline.mean(),
                "augmented_error": new.mean(),
                "reduction": diff.mean(),
                "low": low,
                "high": high,
            }
        )
    contrasts = []
    for label, a, b in (
        ("all_cross_minus_same", ("all", "cross"), ("all", "same")),
        ("mean_cross_minus_random", ("mean", "cross"), ("random", "cross")),
        ("view_cross_minus_random", ("view", "cross"), ("random", "cross")),
        ("view_cross_minus_same", ("view", "cross"), ("view", "same")),
    ):
        delta = gains[a] - gains[b]
        low, high = np.quantile(w @ delta, [0.025, 0.975])
        contrasts.append(
            {"comparison": label, "effect": delta.mean(), "low": low, "high": high}
        )
    out.mkdir(parents=True)
    metric_study._save(out / "contrasts.csv", contrasts)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
