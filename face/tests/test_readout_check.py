from collections import defaultdict

import numpy as np
import pytest

from face.studies import readout
from face.studies import readout_check as check
from face.studies.quality_alignment import _unit


def test_ordered_external_pairs():
    x = _unit(np.random.default_rng(2).normal(size=(5, 4, 7)))
    expected = np.array(
        [
            [[x[i, a] @ x[j, b] for a in (0, 1) for b in (2, 3)] for j in range(5)]
            for i in range(5)
        ]
    )
    np.testing.assert_allclose(check.cross_session(x), expected, atol=1e-14)
    with pytest.raises(ValueError):
        check.cross_session(x[:, :2])


@pytest.mark.parametrize("method", check.IN_DOMAIN)
def test_folded_replay_for_all_methods(method):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(7, 3, 10, 4, 3))
    f, b = rng.normal(size=(12, 4)), rng.normal(size=4)
    y = x.reshape(7, 3, 10, -1) @ f + b
    t, v = np.array([5, 3, 6, 0]), np.array([4, 1, 2])
    example = readout.Inputs.build(x, y).block(t, v)
    val, encode, _ = check._fit(example, method, 10, x[t], f, b)
    np.testing.assert_allclose(encode(x[v, 0], y[v, 0]), val, atol=1e-12)


def test_paired_effects_subtract_before_quantiles():
    draws = defaultdict(list)
    for source in check.STRENGTH:
        for target, methods in ((source, check.IN_DOMAIN), ("pgu", check.PRIMARY)):
            for method in methods:
                for i in range(4):
                    base = np.arange(12).reshape(6, 2) + i
                    draws[source, target, method].append(base + (method == "spatial"))
    for record in check.effects(draws):
        if record["method"].startswith("spatial_minus_"):
            assert record["log_tar_low"] == record["log_tar_high"] == 1.0
    draws["muct", "muct", "affine"].pop()
    with pytest.raises(ValueError, match="Missing seeds"):
        list(check.effects(draws))


def test_plan_fixed_strengths_reproduce_validation():
    import csv

    with (check.PLAN / "grid.csv").open() as source:
        rows = list(csv.DictReader(source))
    for panel, values in check.STRENGTH.items():
        for method, expected in zip(check.IN_DOMAIN, values, strict=True):
            if method == "raw":
                assert expected == 0
                continue
            by_method = [
                r for r in rows if r["method"] == method and r["panel"] == panel
            ]
            means = [
                np.mean(
                    [
                        float(r["log_tar"])
                        for r in by_method
                        if float(r["strength"]) == v
                    ]
                )
                for v in check.ct.GRID
            ]
            assert check.ct.GRID[np.argmax(means)] == expected


def test_span_split_is_orthogonal_and_additive():
    from face.studies.readout_span import split_update

    rng = np.random.default_rng(158)
    f, delta = rng.normal(size=(2, 31, 5))
    inside, outside = split_update(f, delta)
    np.testing.assert_allclose(inside + outside, delta, atol=1e-13)
    np.testing.assert_allclose(f.T @ outside, 0, atol=1e-13)
    coef = np.linalg.lstsq(f, inside, rcond=None)[0]
    np.testing.assert_allclose(f @ coef, inside, atol=1e-13)
    assert np.linalg.norm(delta) ** 2 == pytest.approx(
        np.linalg.norm(inside) ** 2 + np.linalg.norm(outside) ** 2
    )


def test_span_full_matches_fixed_and_refitted_scores():
    from face.studies import readout_span

    rng = np.random.default_rng(75)
    x = rng.normal(size=(12, 3, 10, 5, 2))
    f = rng.normal(size=(10, 5))
    y = x.reshape(12, 3, 10, -1) @ f + np.arange(5)
    block = readout.Inputs.build(x, y).block(np.arange(4), np.arange(4, 12))
    maps = np.concatenate((x[:4].reshape(-1, 5, 2), x[4:, 0].reshape(-1, 5, 2)))
    out = list(readout_span.analyze(block, maps, f, "muct", 100))
    assert [r["case"] for r in out] == ["none", "inside", "outside", "spatial"]
    assert out[-1]["fixed"] == pytest.approx(out[-1]["refit"])
    assert out[0]["between"] == pytest.approx(0, abs=1e-12)
    assert out[1]["update_fraction"] + out[2]["update_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize("views", [4, 10])
def test_direct_cut_and_reject_ties(views):
    from face.studies.readout_replay import counts

    rng = np.random.default_rng(8)
    x = _unit(rng.normal(size=(11, views, 6)))
    x[2] = x[0]
    scores = (
        check.cross_session(x)
        if views == 4
        else check.ct.pairs(x, np.ones((5, 5), bool))
    )
    cut = scores[0, 2, 0]
    result, detail = counts(x, cut)
    n = len(x)
    assert result["ta"] == int((scores[np.arange(n), np.arange(n)] > cut).sum())
    assert result["fa"] == int((scores[~np.eye(n, dtype=bool)] > cut).sum())
    assert result["log_tar"] == pytest.approx(check.ct.calibrate(scores)[0])
    assert np.mean([r["fmr"] for r in detail]) == pytest.approx(result["fmr"])


def test_shift_uses_only_source_calibration():
    from face.studies.readout_shift import ablate

    rng = np.random.default_rng(9)
    fit = rng.normal(size=(9, 3, 10, 5))
    val = rng.normal(size=(15, 10, 5))
    target = rng.normal(size=(18, 4, 5))
    orig = list(ablate(fit, val, target, 100))
    changed = list(ablate(fit, val, 100.0 + target, 100))
    assert len(orig) == len(changed) == 4
    for a, b in zip(orig, changed, strict=True):
        assert a["cut"] == b["cut"]
        assert a["val_log_tar"] == b["val_log_tar"]
        assert a["pgu_neg_mean"] != b["pgu_neg_mean"]
