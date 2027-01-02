"""Isolation and exact ranking checks for the MUCT middle-light dev probe."""

import csv

import numpy as np
import pytest

from face.studies import confuser_middle as study
from face.studies.quality_alignment import _unit


def test_scrambled_middle_rows_are_mapped_to_screened_dev_only():
    train, val, held = study.channel_transfer.split("muct")
    owners = np.r_[held, train[0], val[5], train[3], val[4], train[4], val[0]]
    fit, valid = np.arange(1, 69), np.arange(70, 138)
    ix, middle, mask = study._align(owners, fit, valid)
    np.testing.assert_array_equal(ix, [3, 4, 73, 74])
    np.testing.assert_array_equal(owners[middle], np.r_[train[3:5], val[4:6]])
    np.testing.assert_array_equal(mask, [False, False, True, True])
    with pytest.raises(ValueError, match="unique"):
        study._align(np.r_[owners, owners[0]], fit, valid)
    with pytest.raises(ValueError, match="disjoint"):
        study._align(owners, fit, fit)


def test_both_directions_predict_actual_cross_light_winner_from_middle():
    rng = np.random.default_rng(7991)
    n = 57
    endpoints = _unit(rng.normal(size=(n, 2, 5, 16)))
    middle = _unit(rng.normal(size=(n, 5, 16)))
    center = _unit(middle.mean(1))
    vector = _unit(middle + center[:, None])
    rows = list(study._rates(endpoints, middle))

    def ranks(s):
        np.fill_diagonal(s, -np.inf)
        return np.argsort(-s, axis=1)

    for slot, direction in enumerate(("first_to_last", "last_to_first")):
        observed = [
            hits
            for d, g, m, hits in rows
            if d == direction and g == "cross" and m == "equal_vector"
        ]
        expected = []
        for i, j in np.ndindex(5, 5):
            if i == j:
                continue
            actual = ranks(endpoints[:, slot, i] @ endpoints[:, 1 - slot, j].T)[:, 0]
            prediction = ranks(vector[:, i] @ vector[:, j].T)
            expected.append(
                np.column_stack(
                    (
                        prediction[:, 0] == actual,
                        (prediction[:, :5] == actual[:, None]).any(1),
                    )
                )
            )
        np.testing.assert_array_equal(observed, expected)


def test_wccn_fits_endpoints_only_and_uses_validation_roster():
    rng = np.random.default_rng(7992)
    fit = _unit(rng.normal(size=(68, 10, 16)))
    endpoints = _unit(rng.normal(size=(98, 2, 5, 16)))
    middle = _unit(rng.normal(size=(98, 5, 16)))
    mask = np.arange(98) >= 41
    endpoints[~mask] = middle[~mask] = np.nan
    panels = {
        method: (ends, source)
        for method, ends, source in study._panels(fit, endpoints, middle, mask)
    }
    assert len(panels["dev_a0"][0]) == 98
    np.testing.assert_array_equal(panels["val_a0"][0], endpoints[mask])
    np.testing.assert_array_equal(panels["val_a0_to_wccn"][1], middle[mask])
    images = fit.reshape(68, 2, 5, 16)
    heads = study.pose_transfer.heads(images, rng.normal(size=images.shape), False)
    wccn = next(model for name, model in heads if name == "wccn")
    np.testing.assert_allclose(
        panels["val_wccn"][0], wccn.encode(endpoints[mask]), atol=1e-6
    )
    np.testing.assert_allclose(
        panels["val_wccn"][1], wccn.encode(middle[mask]), atol=1e-6
    )
    np.testing.assert_array_equal(panels["val_a0_to_wccn"][0], panels["val_wccn"][0])


def test_aggregate_outputs_and_paired_query_intervals(tmp_path, monkeypatch):
    rng = np.random.default_rng(7993)
    fit = _unit(rng.normal(size=(68, 10, 16)))
    ends = _unit(rng.normal(size=(98, 2, 5, 16)))
    middle = _unit(rng.normal(size=(98, 5, 16)))
    mask = np.arange(98) >= 41
    monkeypatch.setattr(study.image_train, "SEEDS", (42,))
    monkeypatch.setattr(study.confuser_predict, "_positions", lambda *_: (None, None))
    monkeypatch.setattr(study, "_inputs", lambda *_: (fit, ends, middle, mask))
    out = tmp_path / "summary"
    study.run(tmp_path, out)
    assert {p.name for p in out.iterdir()} == {"summary.csv", "effects.csv"}
    with (out / "summary.csv").open() as f:
        points = {
            (r["panel"], r["split"], r["stratum"], r["source"]): r
            for r in csv.DictReader(f)
        }
    assert len(points) == 4 * 3 * 2 * 7
    with (out / "effects.csv").open() as f:
        effects = list(csv.DictReader(f))
    for r in effects:
        key = r["panel"], r["split"], r["stratum"]

        lhs = float(points[*key, "equal_vector"][r["metric"]])
        rhs = float(points[*key, r["control"]][r["metric"]])
        assert float(r["delta"]) == pytest.approx(lhs - rhs)
    grouped = {m: [] for m in ("centroid", "equal_vector")}
    for direction, stratum, method, hits in study._rates(ends, middle):
        if stratum == "cross" and method in grouped:
            grouped[method].append(hits)
    diff = np.mean(grouped["equal_vector"], 0) - np.mean(grouped["centroid"], 0)
    w = np.random.default_rng(207).multinomial(98, np.full(98, 1 / 98), size=10000) / 98
    for i, metric in enumerate(("top1", "top5")):
        (r,) = (
            t
            for t in effects
            if (t["panel"], t["split"], t["stratum"], t["control"], t["metric"])
            == ("dev_a0", "both", "cross", "centroid", metric)
        )
        np.testing.assert_allclose(
            [float(r["lo"]), float(r["hi"])],
            np.quantile(w @ diff[:, i], [0.025, 0.975]),
        )
    with pytest.raises(FileExistsError):
        study.run(tmp_path, out)
