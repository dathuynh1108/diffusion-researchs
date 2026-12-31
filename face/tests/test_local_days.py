"""Synthetic checks for day-disjoint prediction. No real photos or checkpoints."""

import numpy as np
import pytest

from face.studies import local_days as study


def example():
    rng = np.random.default_rng(28)
    x = np.array([[-20, 0.8], [20, 0.8]] * 4)
    early = [x, x.copy(), x.copy()]
    vectors = [study.unit(rng.normal(size=(8, 6))) for _ in range(3)]
    return early, vectors


def test_population_excludes_own_person_and_is_balanced():
    raw, y = example()
    x = [study.center(study.design(a)) for a in raw]
    reference = study.population(x, y, 0)
    y[0][:] = -20000
    np.testing.assert_allclose(reference, study.population(x, y, 0))
    x[2] = x[2].repeat(4, axis=0)
    y[2] = y[2].repeat(4, axis=0)
    np.testing.assert_allclose(reference, study.population(x, y, 0))


def test_smoothed_mean_and_single_view_prediction():
    raw, y = example()
    estimate = study.weighted(raw[0], y[0], raw[0], (np.inf, np.inf))
    mean = study.unit(y[0].mean(0))
    np.testing.assert_allclose(estimate, np.broadcast_to(mean, estimate.shape))
    nearest = study.weighted(raw[0], y[0], raw[0], (0.05, np.inf))
    np.testing.assert_allclose(nearest[0], study.unit(y[0][::2].mean(0)))
    with pytest.raises(ValueError, match="two endpoints"):
        study.validate(raw[0][:-1], y[0][:-1])


def test_derangement_with_identical_support_and_genuine_personal_signal():
    pytest.importorskip("scipy")
    raw, _ = example()
    donor = study.donor_order(raw)
    assert sorted(donor) == [0, 1, 2] and np.all(donor != np.arange(3))
    x = np.eye(6)
    y = [study.unit(x[i] + raw[i][:, :1] / 40 * x[i + 3]) for i in range(3)]
    pred, _ = study.predict(raw, y, raw[0][:2])
    personal = pred["personal"][:, 0]
    shared = pred["shared"][:, 0]
    assert (personal * y[0][:2]).sum() > (shared * y[0][:2]).sum()
    assert personal[0, 3] < 0 < personal[1, 3]
    assert np.allclose(shared[:, 3], 0)
    assert np.allclose(pred["donor"][:, 0, 3], 0)
    np.testing.assert_allclose(shared, pred["same_view"][:, 0])


def test_validation_cannot_select_own_bandwidth():
    pytest.importorskip("scipy")
    raw, y = example()
    _, baseline = study.predict(raw, y, raw[0])
    y[0] = np.eye(2, 6).repeat(4, axis=0)
    _, changed = study.predict(raw, y, raw[0])
    assert changed[0] == baseline[0]


def test_evaluate_does_not_feed_future_embeddings_to_predict(monkeypatch):
    pytest.importorskip("scipy")
    raw, y = example()
    features = np.vstack(raw).reshape(12, 2, 2)
    all_vectors = np.vstack(y).reshape(12, 2, 6)
    blocks = [([i, i + 1], [i + 2, i + 3]) for i in (0, 4, 8)]
    original = study.predict
    calls = []

    def watch(early, train, query):
        pred, scales = original(early, train, query)
        calls.append((pred["personal"], scales))
        return pred, scales

    monkeypatch.setattr(study, "predict", watch)
    a = study.evaluate(features, all_vectors, blocks)
    all_vectors[[2, 3, 6, 7, 10, 11]] *= -1
    b = study.evaluate(features, all_vectors, blocks)
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    assert calls[0][1] == calls[1][1]
    assert a["endpoints"] != b["endpoints"]
    with pytest.raises(ValueError, match="Day reused"):
        study.evaluate(features, all_vectors, [([0, 1], [1, 2])])
    with pytest.raises(ValueError, match="Reversed"):
        study.evaluate(features, all_vectors, [([0, 3], [1, 2])])
    with pytest.raises(ValueError, match="Day reused"):
        study.evaluate(features, all_vectors, [([0, 1], [2, 3]), ([3, 4], [5, 6])])


def test_macro_metrics_ties_and_rival():
    scores = np.array([[1, 1], [0, 1], [0, 1]])
    rows = study.by_subject(scores, np.array([0, 0, 1]))
    np.testing.assert_allclose(rows, [[0.25, 0.5, 1, -0.5], [1, 1, 0, 1]])
