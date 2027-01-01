"""Dense synthetic references for pooled verification, fusion and risk strata."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import quality_fusion as fusion
from face.studies import quality_risk as risk
from face.studies import quality_study as study


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _panel(rng, n, v, scale):
    x = rng.normal(size=(n, v, 12)) + 1.4 * rng.normal(size=(n, 1, 12))
    magnitude = 1 if scale == 1 else rng.uniform(1.6, 2.2, size=(n, v, 1))
    return _unit(x) * magnitude


def _pairs(z):
    n, v, d = z.shape
    x = z.reshape(n * v, d)
    i, j = np.triu_indices(len(x), 1)
    return (x @ x.T)[i, j], i // v == j // v, i, j


def _draws(rng, n):
    return np.vstack((np.ones(n, dtype=int), rng.multinomial(n, np.ones(n) / n, 6)))


def _area(pos, neg):
    # Integrate strict decisions over the actual constant-budget intervals.
    edges = np.r_[
        1e-4, np.arange(len(neg) // 10000 + 1, len(neg) // 1000 + 1) / len(neg), 1e-3
    ]
    cuts = np.sort(neg)[::-1][len(neg) // 10000 : len(neg) // 1000 + 1]
    return np.diff(np.log10(edges)) @ np.mean(pos[:, None] > cuts, axis=0)


@pytest.mark.parametrize("views,scale", [(5, 1), (8, 8)])
def test_measure_matches_unclipped_calibration_and_resampled_test_roc(views, scale):
    rng = np.random.default_rng(199)
    val, test = (_panel(rng, n, views, scale) for n in (22, 35))
    v, t = _draws(rng, len(val)), _draws(rng, len(test))
    point, areas = study.measure(val, test, (v, t), scale=scale)
    scores, genuine, _, _ = _pairs(val)
    calibration = np.sort(scores[~genuine])[::-1]
    scores, genuine, i, j = _pairs(test)
    pos, neg = scores[genuine], scores[~genuine]
    for d in (1000, 10000):
        cut = calibration[len(calibration) // d]
        if scale != 1:
            assert cut > 1 and (pos > cut).any() and (neg > cut).any()
        assert_allclose(point[f"threshold_{d}"], cut, rtol=0, atol=1e-14)
        assert point[f"tar_{d}"] == np.mean(pos > cut)
        assert point[f"far_{d}"] == np.mean(neg > cut)
        assert point[f"roc_{d}"] == np.mean(pos > np.sort(neg)[::-1][len(neg) // d])
    assert point["log_tar"] == areas[0]
    assert len(areas) == len(t)
    for value, weights in zip(areas, t, strict=True):
        a, b = weights[i // views], weights[j // views]
        expected = _area(np.repeat(pos, a[genuine]), np.repeat(neg, (a * b)[~genuine]))
        assert_allclose(value, expected, rtol=0, atol=1e-14)


def test_strict_ties_and_scale_guard():
    z = np.full((4, 5, 1), 2.0)
    w = np.ones((1, len(z)), dtype=int)
    point, areas = study.measure(z, z, (w, w), scale=8)
    assert areas[0] == 0
    for d in (1000, 10000):
        assert point[f"threshold_{d}"] == 4
        assert point[f"tar_{d}"] == point[f"far_{d}"] == point[f"roc_{d}"] == 0
    with pytest.raises(ValueError, match="unclipped"):
        study.measure(z, z * 4, (w, w), scale=8)


def _check_effects(rows, expected, family):
    # Maximize over the designated comparisons inside each paired draw.
    maxima = [
        max(abs(expected[name][j] - expected[name][0]) for name in family)
        for j in range(1, len(expected[family[0]]))
    ]
    radius = np.percentile(maxima, 95)
    for name, values in expected.items():
        row = rows[name]
        assert_allclose(row["delta"], values[0], atol=1e-14)
        assert_allclose(
            [row["lo"], row["hi"]], np.percentile(values[1:], [2.5, 97.5]), atol=1e-14
        )
        if name in family:
            assert_allclose(
                [row["sim_lo"], row["sim_hi"]],
                values[0] + np.array([-radius, radius]),
                atol=1e-14,
            )
        else:
            assert row["sim_lo"] == row["sim_hi"] == ""


def test_factorial_source_effects_average_seeds_before_simultaneous_bands():
    rng = np.random.default_rng(1157)
    scores = {name: rng.random((4, 17)) for name in study.METHODS}
    seen, both, p, n = (scores[key] for key in ("seen", "both", "new_pos", "new_neg"))
    effects = {f"both-{k}": both - x for k, x in scores.items() if k != "both"}
    effects.update(
        {
            "graph-raw": scores["graph"] - scores["raw"],
            "source_pos": ((p - seen) + (both - n)) / 2,
            "source_neg": ((n - seen) + (both - p)) / 2,
        }
    )
    rows = {r["comparison"]: r for r in study.effects(scores)}
    assert rows.keys() == effects.keys()
    for name, delta in effects.items():
        assert rows[name]["positive"] == (delta[:, 0] > 0).sum()
    _check_effects(
        rows, {k: v.mean(0) for k, v in effects.items()}, ["source_pos", "source_neg"]
    )


def test_consensus_and_variant_scores_match_cross_encoder_dot_products(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(643)
    xs = [rng.normal(size=(6, 5, 12)) * k for k in (0.1, 2, 4, 1)]
    rotations = np.stack([np.linalg.qr(rng.normal(size=(12, 12)))[0] for _ in xs])
    flat = [_unit(x).reshape(-1, 12) for x in xs]
    rotated = [x @ r for x, r in zip(flat, rotations, strict=True)]
    s = np.mean([x @ x.T for x in flat], axis=0)
    dots = np.mean([x @ y.T for x in rotated for y in rotated], axis=0)
    radius = np.sqrt(np.diag(dots))
    product = np.outer(radius, radius)
    c, r = fusion.consensus(xs, rotations)
    assert_allclose(c.reshape(-1, 12), np.mean(rotated, axis=0), atol=1e-14)
    assert_allclose(r[..., 0], radius.reshape(6, 5), atol=1e-14)
    with pytest.raises(ValueError, match="Degenerate"):
        fusion.consensus([xs[0], -xs[0]], np.stack([np.eye(12)] * 2))

    folder = tmp_path / "quality" / "maps"
    folder.mkdir(parents=True)
    for name in (
        "raw",
        "graph",
        "both",
        "centroids",
        "anchor43",
        "anchor44",
        "anchor45",
    ):
        np.save(folder / f"{name}.npy", rotations)
    monkeypatch.setattr(fusion, "_encode", lambda runs, arrays, method: arrays)
    actual = {name: (z, scale) for name, z, scale in fusion.variants(tmp_path, xs)}
    shuffled = np.random.default_rng(1541).permutation(radius)
    expected = {
        "graph_mean": s,
        "graph": dots / product,
        "dot": dots,
        "mean_over_r": s / product,
        "inverse": dots / product**2,
        "permuted": dots / np.outer(shuffled, shuffled),
    }
    for name, gram in expected.items():
        z, scale = actual[name]
        assert scale == (1 if name in ("graph", "graph_mean") else 8)
        rows = z.reshape(len(radius), -1)
        assert_allclose(rows @ rows.T, gram, rtol=1e-12, atol=1e-14)


def test_fusion_simultaneous_bands_cover_only_the_five_mechanism_contrasts():
    rng = np.random.default_rng(491)
    names = (
        "graph",
        "graph_mean",
        "both",
        "both_mean",
        "raw",
        "raw_mean",
        "dot",
        "mean_over_r",
        "inverse",
        "permuted",
        "unaligned",
        "centroids",
        "anchor43",
        "anchor44",
        "anchor45",
    )
    scores = {k: rng.random(21) * 0.1 for k in names}
    scores["permuted"][2:] = 1
    family = [
        "dot-graph_mean",
        "graph-dot",
        "mean_over_r-graph_mean",
        "graph-mean_over_r",
        "inverse-graph",
    ]
    rows = {r["comparison"]: r for r in fusion.effects(scores)}
    assert set(family) <= rows.keys() and "graph-graph_mean" in rows
    effects = {}
    for key in rows:
        a, b = key.split("-")
        effects[key] = scores[a] - scores[b]
    _check_effects(rows, effects, family)


@pytest.mark.parametrize("case", ["mixed", "all_low", "no_low", "ties"])
def test_risk_uses_one_pooled_cut_and_either_low_endpoint(case):
    rng = np.random.default_rng(414)
    z = _panel(rng, 36, 5, 8)
    low = rng.random(z.shape[:2]) < 0.18
    if case == "ties":
        z = np.sign(z) * 0.5
    elif case != "mixed":
        low[:] = case == "all_low"
    values, genuine, i, j = _pairs(z)
    flagged = low.ravel()[i] | low.ravel()[j]
    negatives = np.sort(values[~genuine])[::-1]
    rows = {(r["denominator"], r["stratum"]): r for r in risk.counts(z, low)}
    assert len(rows) == 4
    for d in (1000, 10000):
        cut = negatives[len(negatives) // d]
        assert cut > 1
        for stratum, mask in (("low", flagged), ("other", ~flagged)):
            row = rows[d, stratum]
            assert_allclose(row["threshold"], cut, rtol=0, atol=1e-14)
            for matching, total, count, rate in (
                (genuine, "genuine", "tp", "tar"),
                (~genuine, "impostors", "fa", "fmr"),
            ):
                scores = values[matching & mask]
                assert row[total] == len(scores)
                assert row[count] == (scores > cut).sum()
                assert row[rate] == (np.mean(scores > cut) if len(scores) else "")


def test_risk_rejects_unaligned_flags_and_invalid_magnitudes():
    z = np.ones((8, 5, 1))
    low = np.zeros((8, 5), dtype=bool)
    for bad in (low[:-1], low.astype(int)):
        with pytest.raises(ValueError):
            list(risk.counts(z, bad))
    with pytest.raises(ValueError):
        list(risk.counts(z * 8, low))
