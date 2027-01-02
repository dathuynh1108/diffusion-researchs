"""Synthetic isolation, score and ranking checks for the MUCT dev probe."""

import csv

import numpy as np
import pytest

from face.studies import confuser_predict as study
from face.studies.quality_alignment import _unit


@pytest.mark.parametrize("slope", [-0.4, 0.38, 1.1])
def test_fit_uses_only_impostors_and_clips_to_a_convex_mix(slope):
    rng = np.random.default_rng(271)
    c, v = rng.normal(size=(2, 20, 20))
    t = c + 0.3 + slope * (v - c)
    np.fill_diagonal(t, 10000)
    assert study._weight(c, v, t) == pytest.approx(np.clip(slope, 0, 1))
    with pytest.raises(ValueError, match="No variation"):
        study._weight(c, c, t)


def test_mixed_scores_match_direct_ranking_with_self_exclusion():
    rng = np.random.default_rng(272)
    c, q, g = _unit(rng.normal(size=(3, 68, 16)))
    for w in (0, 0.41, 0.5, 1):
        result = study._mixed_ranks(c, q, g, w)
        scores = (1 - w) * (c @ c.T) + w * (q @ g.T)
        np.fill_diagonal(scores, -np.inf)
        rank = np.argsort(np.argsort(-scores, axis=1), axis=1)
        np.testing.assert_array_equal(result.first, scores.argmax(axis=1))
        np.testing.assert_array_equal(result.five, rank < 5)
        np.testing.assert_array_equal(
            np.flatnonzero(result.tail), np.sort(np.argsort(-scores.ravel())[:4])
        )


def test_development_mapping_validates_both_screened_sets(monkeypatch, tmp_path):
    train, val, test = study.channel_transfer.split("muct")
    keep = (train[1:], val[:-1], test)
    monkeypatch.setattr(study.channel_screen, "screen", lambda *_: (keep, {}))
    a, b = study._positions(tmp_path)
    dev = np.r_[train, val]
    np.testing.assert_array_equal(dev[a], train[1:])
    np.testing.assert_array_equal(dev[b], val[:-1])
    for bad in (train[:2], test[:2], val[[0, 0]]):
        keep = (train, bad, test)
        with pytest.raises(ValueError, match="separate"):
            study._positions(tmp_path)


def test_scalar_and_vector_controls_use_only_the_relevant_source_views():
    source = _unit(np.random.default_rng(274).normal(size=(68, 5, 20)))
    i, j = 1, 4
    results = dict(study._controls(source))[i, j]
    scores = np.stack(
        [source[:, a] @ source[:, b].T for a, b in study.pose_overlap.PAIRS]
    )
    mean = scores.mean(0)
    # Repeat the selected camera as a sixth sample to double its contribution.
    double = _unit(np.stack([source.sum(1) + source[:, k] for k in (i, j)]))
    center = _unit(source.sum(1))
    direct = {
        "raw_mean": mean,
        "maximum": scores.max(0),
        "mean_plus_sd": mean + scores.std(0),
        "double_view": double[0] @ double[1].T,
        "equal_vector": _unit(center + source[:, i]) @ _unit(center + source[:, j]).T,
    }
    assert results.keys() == direct.keys()
    for name, matrix in direct.items():
        np.fill_diagonal(matrix, -np.inf)
        np.testing.assert_array_equal(results[name].first, matrix.argmax(1))
        rank = np.argsort(np.argsort(-matrix, axis=1), axis=1)
        np.testing.assert_array_equal(results[name].five, rank < 5)


def test_cli_originals_only_and_bidirectional_controls(tmp_path, monkeypatch):
    train, val, test = study.channel_transfer.split("muct")
    screened = train[:-1], val[1:], test
    monkeypatch.setattr(study.channel_screen, "screen", lambda *_: (screened, {}))
    monkeypatch.setattr(study.image_train, "SEEDS", (42,))
    monkeypatch.setattr(study.image_train, "sha", lambda _: "checked")
    monkeypatch.setattr(study, "row", lambda *a, **k: {"features": "checked"})
    z = np.full((138, 3, 10, 16), np.nan)
    a, b = study._positions(tmp_path)
    rng = np.random.default_rng(273)
    z[a, 0] = _unit(rng.normal(size=(len(a), 10, 16)))
    z[b, 0] = _unit(rng.normal(size=(len(b), 10, 16)))
    monkeypatch.setattr(study.channel_resplit, "_development", lambda *_: (z, None))
    out = tmp_path / "dev"
    study.run(tmp_path, out)
    with (out / "cameras.csv").open() as f:
        points = list(csv.DictReader(f))
    assert len(points) == 2 * 25 * 7
    assert {r["owners"] for r in points} == {"68"}
    assert {r["tail_pairs"] for r in points} == {"4"}
    for side, direction in enumerate(("first_to_last", "last_to_first")):
        panel = z[b, 0].reshape(len(b), 2, 5, -1)[:, [side, 1 - side]]
        prior = {
            (i, j, method): hits
            for i, j, method, _, hits in study.pose_overlap._probes(panel)
        }
        for r in points:
            if r["split"] != direction:
                continue
            ref = {
                "view": "matched",
                "view_disjoint": "disjoint",
                "centroid": "centroid",
            }
            if r["source"] in ref:
                i = "abcde".index(r["query_camera"])
                j = "abcde".index(r["gallery_camera"])
                np.testing.assert_allclose(
                    [float(r[key]) for key in study.pose_overlap.METRICS],
                    prior[i, j, ref[r["source"]]],
                )
    with (out / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    cross = {
        r["source"]: r for r in rows if r["split"] == "both" and r["stratum"] == "cross"
    }
    with (out / "effects.csv").open() as f:
        effects = list(csv.DictReader(f))
    assert len(effects) == 10
    for effect in effects:
        assert int(effect["queries"]) == len(b)
        metric = effect["metric"]
        expected = float(cross[effect["method"]][metric]) - float(
            cross[effect["control"]][metric]
        )
        assert float(effect["delta"]) == pytest.approx(expected)
        assert float(effect["lo"]) <= float(effect["hi"])
    for r in rows:
        if r["split"] == "both":
            paired = [
                float(t["top1"])
                for t in points
                if r["source"] == t["source"] and r["stratum"] == t["stratum"]
            ]
            assert float(r["top1"]) == pytest.approx(np.mean(paired))
    followup = tmp_path / "controls"
    study.run(tmp_path, followup, controls=True)
    assert {p.name for p in followup.iterdir()} == {"summary.csv", "effects.csv"}
    with (followup / "summary.csv").open() as f:
        controls = {
            r["source"]: r
            for r in csv.DictReader(f)
            if r["split"] == "both" and r["stratum"] == "cross"
        }
    for name, previous in cross.items():
        assert controls[name] == previous
    with (followup / "effects.csv").open() as f:
        more = list(csv.DictReader(f))
    assert more[: len(effects)] == effects
    paired = {(r["control"], r["metric"]): r for r in more[len(effects) :]}
    for name in ("double_view", "equal_vector"):
        for metric in ("top1", "top5"):
            diff = float(controls["equal"][metric]) - float(controls[name][metric])
            assert float(paired[name, metric]["delta"]) == pytest.approx(diff)
    with pytest.raises(FileExistsError):
        study.run(tmp_path, out)
    z[b[0], 0, 5] = z[b[0], 0, 0]
    with pytest.raises(ValueError, match="Repeated"):
        study.run(tmp_path, tmp_path / "repeat")
