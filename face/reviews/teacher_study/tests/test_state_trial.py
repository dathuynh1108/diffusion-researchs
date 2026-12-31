"""Synthetic invariants for the outside-gallery verifier and fixed-budget trials."""

import json

import numpy as np
import pytest
from face.reviews.teacher_study.analysis import state_model as model
from face.reviews.teacher_study.analysis import state_trial as trial
from face.reviews.teacher_study.analysis.cfp import unit
from face.studies.connectivity import edges
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit


@pytest.fixture(scope="module")
def panels():
    # Odd roster size gives complementary masks of unequal sizes, and enough
    # negatives for both the 10^-3 and 10^-4 empirical budgets to be positive.
    rng = np.random.default_rng(7748)
    z = unit(rng.normal(size=(162, 1, 18)) + 0.8 * rng.normal(size=(162, 14, 18)))
    a, b, c, d, e, f = np.split(z, 6)
    return trial.data(a, b), trial.data(c, d), trial.data(e, f)


@pytest.fixture(scope="module")
def fitted(panels):
    trained = trial.train(*panels[:2])
    return json.loads(json.dumps(trained, allow_nan=False))


def test_slots_and_one_or_two_covered_photos_keep_bank_width(panels, fitted):
    rng = np.random.default_rng(844)
    z, donor = unit(rng.normal(size=(2, 9, 14, 18)))
    for frontal, start in ((False, 10), (True, 4)):
        x, r, aux = trial.data(z, donor, frontal)
        assert_array_equal(x[0], z[:, start : start + 4].swapaxes(0, 1))
        assert_array_equal(x[1], z[:, :4].swapaxes(0, 1))
        assert_array_equal(r, z[:, 8:10])
        assert_array_equal(aux, donor[:, 8:10])
    x, own, aux = panels[2]
    masks = trial.masks(len(own))
    assert_array_equal(masks["half"], ~masks["other"])
    assert masks["full"].all() and not masks["external"].any()
    for name, mask in masks.items():
        results = []
        for shots in (1, 2):
            bank = aux.copy()
            bank[mask, :shots] = own[mask, :shots]
            expected = model.predict(x, bank.reshape(-1, x.shape[-1]), fitted)
            actual = trial.score(panels[2], fitted, mask, shots=shots)
            for key, scores in expected.items():
                assert_allclose(actual[key], scores, atol=1e-12)
            results.append(actual)
        assert_array_equal(results[0]["cosine"], results[1]["cosine"])
        identical = np.allclose(results[0]["diffuse"], results[1]["diffuse"])
        assert identical == (name == "external")


def test_fit_equal_class_mass_and_calibration_gate(panels, fitted):
    x, own, aux = panels[0]
    n, _, d = own.shape
    raw = model.affinity(*x)
    same = np.broadcast_to(np.eye(n, dtype=bool), raw.shape)
    b, w = fitted["direct"]
    probability = expit(b + w * raw)
    # The unpenalized intercept balances the class means despite 26:1 counts.
    assert_allclose(probability[same].mean() + probability[~same].mean(), 1, atol=1e-4)
    a, t = fitted["presence"]
    inside, outside = [], []
    for mask in (np.arange(n) < n // 2, np.arange(n) >= n // 2):
        refs = np.where(mask[:, None, None], own, aux).reshape(-1, d)
        p = expit(a + t * np.sort(x @ refs.T, axis=-1)[..., -2])
        inside.append(p[..., mask].ravel())
        outside.append(p[..., ~mask].ravel())
    pos, neg = np.concatenate(inside).mean(), np.concatenate(outside).mean()
    assert pos > neg
    assert_allclose(pos + neg, 1, atol=1e-4)
    x, _, aux = panels[1]
    support = np.sort(x @ aux.reshape(-1, d).T, axis=-1)[..., -2]
    limit = np.sort(support.ravel())[-(support.size // 100) - 1]
    assert_allclose(fitted["gate"], limit)
    assert (support > fitted["gate"]).sum() == support.size // 100


def test_evidence_limits_and_symmetry():
    p = np.array([0.0, 1.0, 0.0, 0.5, 1.0])
    q = np.array([0.0, 1.0, 1.0, 0.5, 1.0])
    h = np.array([0.0, 1.0, 1.0, 1.0, 0.0])
    expected = 3 + np.log([2, 2, 1e-30, 1, 1e-30])
    assert_allclose(model.evidence(3, p, q, h), expected)
    assert_allclose(model.evidence(3, q, p, h), expected)


def test_independent_pairs_and_root_bounds(panels, fitted):
    x, own, aux = panels[2]
    refs = np.vstack((own[:12], aux[12:])).reshape(-1, x.shape[-1])
    scores = model.predict(x, refs, fitted)
    for p, f, i, j in [(0, 3, 5, 5), (3, 1, 17, 9), (1, 2, 16, 13)]:
        pair = np.stack([x[0, p, i], x[1, f, j]])[:, None, None]
        single = model.predict(pair, refs, fitted)
        for key, values in scores.items():
            assert values.shape == (16, len(own), len(own))
            assert np.isfinite(values).all()
            assert_allclose(single[key].item(), values[4 * p + f, i, j], atol=1e-10)

    s = scores["cross"]
    for name in ("overlap", "diffuse", "link"):
        root = scores[name + "_root"]
        bounded = scores[name + "_bounded"]
        null = scores["link_null" if name == "link" else name]
        assert np.all(root <= null + 1e-12)
        assert np.all(root <= scores[name + "_conflict"] + 1e-12)
        assert np.all(root <= bounded + 1e-12)
        assert np.all((s - 2 - 1e-12 <= bounded) & (bounded <= s + 1e-12))
    assert np.all(scores["link_root"] <= scores["link_binary"] + 1e-12)
    b, w = fitted["direct"]
    assert_allclose(
        scores["direct_bounded"] - (b + w * scores["cosine"]),
        scores["diffuse_bounded"] - s,
        atol=1e-12,
    )


def test_shuffled_step_changes_only_graph_evidence(panels, fitted):
    x, own, _ = panels[2]
    refs = own.reshape(-1, x.shape[-1])
    scores = model.predict(x, refs, fitted)
    links, graph, _ = edges(x.reshape(-1, x.shape[-1]), refs)
    roots = np.sqrt(graph.sum(1))
    step = graph / np.outer(roots, roots)
    entry = links / roots
    order = np.random.default_rng(4507).permutation(len(refs))
    a, t = fitted["presence"]
    p, q = expit(a + t * np.sort(x @ refs.T, axis=-1)[..., -2])
    for name, matrix in (("diffuse", step), ("shuffled", step[np.ix_(order, order)])):
        u, v = unit(entry + entry @ matrix).reshape(*x.shape[:-1], -1)
        h = np.einsum("aid,bjd->abij", u, v).clip(0, 1)
        expected = model.evidence(
            scores["cross"].reshape(h.shape), p[:, None, :, None], q[None, :, None], h
        )
        assert_allclose(expected.reshape(scores[name].shape), scores[name], atol=1e-10)
    assert not np.allclose(scores["diffuse"], scores["shuffled"])


def test_worst_calibration_and_coverage_accounting(panels, fitted):
    n = len(panels[1][1])
    masks = trial.masks(n)
    negatives = ~np.eye(n, dtype=bool)
    calibration = [trial.score(panels[1], fitted, m) for m in masks.values()]
    mask = masks["half"]
    scores = trial.score(panels[2], fitted, mask)
    rows = list(trial.evaluate(scores, fitted, mask))
    assert len(rows) == 4 * len(scores)
    for row in rows:
        name, d = row["method"], row["denom"]
        source = calibration if row["rule"] == "fixed" else [scores]
        budget = 16 * n * (n - 1) // d

        def threshold(key, budget=budget, source=source):
            return max(
                np.sort(z[key][:, negatives].ravel())[-budget - 1] for z in source
            )

        assert_allclose(row["threshold"], threshold(name))
        if row["rule"] == "roc":
            assert row["fa"] == budget
        accepted = scores[name] > row["threshold"]
        hits = accepted.diagonal(axis1=-2, axis2=-1)
        ref = scores["cross"].diagonal(axis1=-2, axis2=-1) > threshold("cross")
        assert row["genuine"] == 16 * n
        assert row["impostors"] == 16 * n * (n - 1)
        assert row["tp_in"] == hits[:, mask].sum()
        assert row["tp_out"] == hits[:, ~mask].sum()
        assert row["tp"] == row["tp_in"] + row["tp_out"]
        assert row["fixed"] == (hits & ~ref).sum()
        assert row["lost"] == (~hits & ref).sum()
        _, i, j = np.nonzero(accepted & negatives)
        counts = np.bincount(mask[i].astype(int) + mask[j], minlength=3)
        assert_array_equal(counts, [row["fa0"], row["fa1"], row["fa2"]])
        assert row["fa"] == counts.sum()
        assert row["tar"] == row["tp"] / row["genuine"]
        assert row["far"] == row["fa"] / row["impostors"]


def test_ties_do_not_open_gate_or_spend_false_accept_budget():
    x = np.tile([1.0, 0.0], (2, 4, 27, 1))
    refs = np.tile([0.0, 1.0], (4, 1))
    limit = model.gate(x, refs)
    assert limit == 0
    assert_array_equal(model.features(x, refs, limit)["updated"], x)
    scores = {"cross": np.ones((16, 27, 27))}
    fitted = {"thresholds": {"1000": {"cross": 1.0}}}
    for row in trial.evaluate(scores, fitted, trial.masks(27)["half"]):
        assert row["impostors"] // row["denom"] > 0
        assert row["tp"] == row["fa"] == 0
