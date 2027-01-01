"""Synthetic calibration and held-check tests. No public benchmark files needed."""

import numpy as np
import pytest

from face.reviews.teacher_study.analysis import cluster_ci, compact_eval
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.studies import quality_calibration as study
from face.studies import quality_cfp_alignment, quality_muct


def toy(seed, views=14):
    rng = np.random.default_rng(seed)
    first = unit(rng.normal(size=(18, 1, 8)) + rng.normal(size=(18, views, 8)))
    rotation = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    second = unit(first @ rotation.T + rng.normal(size=first.shape) * 0.14)
    return (first, second), np.stack([np.eye(8), rotation])


def panel(seed):
    return study.Pairs.build(*toy(seed), slice(10, 14), slice(10))


def test_matches_cfp_and_unclipped_muct():
    xs, maps = toy(4)
    pairs = study.Pairs.build(xs, maps, slice(10, 14), slice(10))
    prior = quality_cfp_alignment._scores(*xs, maps[1])
    for label in ("aligned", "score_mean", "inverse"):
        ref = quality_cfp_alignment.DIAGNOSTIC if label == "inverse" else label
        np.testing.assert_allclose(pairs.score(label), prior[ref], atol=1e-13)
    rng = np.random.default_rng(82)
    xs = [unit(rng.normal(size=(18, 10, 8))) for _ in range(4)]
    maps = np.array([np.linalg.qr(rng.normal(size=(8, 8)))[0] for _ in xs])
    pairs = study.Pairs.build(xs, maps, slice(5), slice(5, 10))
    center = np.mean([x @ r for x, r in zip(xs, maps, strict=True)], axis=0)
    norm = np.linalg.norm(center, axis=-1, keepdims=True)
    direct = quality_muct._dot((center / norm**2).reshape(18, 2, 5, 8))
    np.testing.assert_allclose(
        pairs.score("inverse"), direct.transpose(2, 0, 1), atol=1e-13
    )
    assert pairs.score("inverse").max() > 1
    assert pairs.score("score_mean_over_product2").max() > 1
    with pytest.raises(ValueError, match="orthogonal"):
        study.Pairs.build(xs, maps * 2, slice(5), slice(5, 10))


def test_candidates_threshold_equivalence_and_no_clipping():
    pairs = panel(72)
    tau = compact_eval.cutoff(pairs.cosine, 1000)
    np.testing.assert_array_equal(
        pairs.score("inverse") > tau, pairs.score("add_tau", tau) > tau
    )
    np.testing.assert_allclose(pairs.score("power", 1), pairs.score("inverse"))
    np.testing.assert_allclose(
        pairs.score("add_min", 0.25), pairs.cosine + 0.25 * (1 - pairs.minimum)
    )
    np.testing.assert_allclose(
        pairs.score("add_product", 2), pairs.cosine + 2 * (1 - pairs.product)
    )
    np.testing.assert_allclose(
        pairs.score("score_mean_over_product2"), pairs.score_mean / (pairs.product**2)
    )
    assert pairs.score("add_product", 4).max() > 1


def test_selection_is_calibration_only_and_breaks_ties_low():
    cal = panel(81)
    params, grid = study.select(cal)
    assert len(grid) == 17
    assert params["add_tau"] == compact_eval.cutoff(cal.cosine, 1000)
    for name, options in study.GRIDS.items():
        assert params[name] == max(
            options,
            key=lambda p: compact_eval.summarize(cal.score(name, p))["log_tar"][0],
        )
    ones = np.ones_like(cal.cosine)
    trivial = study.Pairs(cal.cosine, cal.score_mean, ones, ones)
    best, _ = study.select(trivial)
    assert all(best[k] == 0 for k in study.GRIDS)
    outputs = [study.verify(cal, panel(i), seed=8, reps=19) for i in (22, 23)]
    assert outputs[0][0] == outputs[1][0] == grid
    for a, b in zip(outputs[0][1], outputs[1][1], strict=True):
        for field in ("method", "parameter", "threshold_1000", "threshold_10000"):
            assert a[field] == b[field]


def test_all_conditional_intervals_share_check_weights():
    cal, check = panel(9), panel(74)
    seed, reps = 351, 29
    grid, rows, effects = study.verify(cal, check, seed=seed, reps=reps)
    assert len(rows) == 8 and len(effects) == 7
    assert all(np.isscalar(v) for r in grid + rows + effects for v in r.values())
    w, _ = cluster_ci._owner_weights(18, reps, seed)
    off = ~np.eye(18, dtype=bool)
    pair_weights = np.array([np.outer(row, row)[off] for row in w])
    samples = {}
    for row in rows:
        method = row["method"]
        a, b = [p.score(method, row["parameter"]) for p in (cal, check)]
        samples[method] = compact_eval.summarize(b, reps=reps, seed=seed)
        for den in (1000, 10000):
            neg = a[:, off].ravel()
            cut = np.sort(neg)[-(len(neg) // den) - 1]
            assert cut == row[f"threshold_{den}"]
            fa = pair_weights @ (b[:, off] > cut).sum(0)
            tp = w @ (b[:, ~off] > cut).sum(0)
            assert row[f"fixed_fa_{den}"] == fa[0] and row[f"fixed_tp_{den}"] == tp[0]
            samples[method][f"fixed_tar_{den}"] = tp / 720
            samples[method][f"fixed_fmr_{den}"] = fa / (40 * pair_weights.sum(1))
    for row in effects:
        assert row["rhs"] == "inverse"
        for metric, left in samples[row["lhs"]].items():
            delta = left - samples["inverse"][metric]
            assert row[metric + "_delta"] == pytest.approx(delta[0])
            np.testing.assert_allclose(
                [row[metric + "_low"], row[metric + "_high"]],
                np.quantile(delta[1:], [0.025, 0.975]),
            )


def test_cfp_omits_development(monkeypatch):
    xs, maps = toy(918)
    panels = {
        name: Panel(np.concatenate((x, np.full_like(x, np.nan), x)), np.zeros((54, 14)))
        for name, x in zip(("cnn", "vit"), xs, strict=True)
    }
    monkeypatch.setattr(study.metric_cfp, "load", lambda _: panels)
    monkeypatch.setattr(study.metric_cfp, "training", lambda _: None)
    monkeypatch.setattr(quality_cfp_alignment, "_rotation", lambda _: (maps[1], 100))
    a, b = study._cfp(None, None)
    np.testing.assert_array_equal(a.cosine, b.cosine)
