"""Class graph, withheld query isolation, and exact wrong-prototype ranking."""

import csv

import numpy as np
import pytest

from face.studies import margin_probe as study
from face.studies.quality_alignment import _unit


def test_shared_affinity_and_two_hop_have_distinct_normalizers():
    centers = _unit(np.random.default_rng(756).normal(size=(22, 12)))
    graph = study._graph(centers)
    g = centers @ centers.T
    k = np.exp(g / 0.05)
    np.fill_diagonal(k, 0)
    p = k / k.sum(axis=1, keepdims=True)
    raw = p @ p.T
    np.testing.assert_allclose(
        graph["shared"], raw / np.sqrt(np.outer(raw.diagonal(), raw.diagonal()))
    )
    np.testing.assert_allclose(graph["degree"][0], np.log(k.sum(0)))
    np.testing.assert_allclose(graph["two_hop"], p @ p)
    np.testing.assert_allclose(graph["two_hop"].sum(1), 1)
    assert not np.allclose(graph["shared"], graph["two_hop"])


def test_targets_and_ranks_exclude_the_true_class_even_when_it_dominates():
    rng = np.random.default_rng(895)
    centers = _unit(rng.normal(size=(23, 11)))
    photos = _unit(centers[:, None] + 0.02 * rng.normal(size=(23, 8, 11)))
    scores = photos @ centers.T
    ix = np.arange(len(centers))
    assert (scores.argmax(2) == ix[:, None]).all()
    targets = study._targets(centers, photos)
    np.testing.assert_array_equal(targets, np.argsort(-scores, axis=2)[:, :, 1])
    for matrix in study._graph(centers).values():
        actual = study._rates(matrix, targets)
        expected = []
        for i, labels in enumerate(targets):
            others = matrix[i, np.arange(len(centers)) != i]
            ranks = np.array([1 + (others > matrix[i, j]).sum() for j in labels])
            expected.append(
                [(ranks == 1).mean(), (ranks <= 5).mean(), np.mean(1 / ranks)]
            )
        np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match="Ambiguous"):
        study._targets(np.eye(7), np.eye(7)[:, None])


def test_held_queries_cannot_fit_their_own_scores():
    rng = np.random.default_rng(210)
    n = 64
    graph = study._graph(_unit(rng.normal(size=(n, 18))))
    x = graph["direct"]
    ix = np.arange(n)
    targets = (ix[:, None] + rng.integers(1, n, (n, 8))) % n
    before = list(study._conditional(graph, targets))
    held = np.random.default_rng(9147).permutation(n)[: n // 2]
    targets[held] = np.argsort(-x, axis=1)[held, 1:9]
    after = list(study._conditional(graph, targets))
    for (_, a, wa), (_, b, wb) in zip(before, after, strict=True):
        np.testing.assert_array_equal(a[held], b[held])
        np.testing.assert_array_equal(wa[0], wb[0])
        assert not np.allclose(wa[1], wb[1])


def test_fit_recovers_a_known_conditional_logit():
    # Among seven candidates, the selected one has odds 3:1 versus each other.
    n = 8
    x = np.zeros((n, n, 1))
    ix = np.arange(n)
    x[ix, ix] = 100
    x[ix, (ix + 1) % n] = 1
    targets = (ix[:, None] + [1, 1, 1, 2, 3, 4, 5, 6, 7]) % n
    w = study._fit(x, ix, targets)
    assert w[0] == pytest.approx(np.log(3), abs=1e-6)


def test_aggregate_outputs_and_paired_differences(monkeypatch, tmp_path):
    def inputs(runs, seed):
        rng = np.random.default_rng(seed)
        return _unit(rng.normal(size=(50, 24))), _unit(rng.normal(size=(50, 8, 24)))

    monkeypatch.setattr(study, "_inputs", inputs)
    out = tmp_path / "probe"
    study.run(tmp_path, out)
    assert {p.name for p in out.iterdir()} == {
        "points.csv",
        "summary.csv",
        "fit.csv",
        "effects.csv",
    }
    with (out / "summary.csv").open() as f:
        rates = {r["method"]: r for r in csv.DictReader(f)}
    with (out / "effects.csv").open() as f:
        effects = list(csv.DictReader(f))
    assert len(rates) == 6 and len(effects) == 12
    for r in effects:
        key = r["metric"]
        diff = float(rates[r["method"]][key]) - float(rates[r["control"]][key])
        assert float(r["delta"]) == pytest.approx(diff)
        assert float(r["lo"]) <= float(r["hi"])
    with pytest.raises(FileExistsError):
        study.run(tmp_path, out)


def test_cache_mismatch_rejected_before_loading_vectors(monkeypatch, tmp_path):
    monkeypatch.setattr(study.image_train, "sha", lambda _: "other")
    with pytest.raises(ValueError, match="Training input hash"):
        study._inputs(tmp_path, 42)
