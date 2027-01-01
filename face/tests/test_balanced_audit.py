"""Independent synthetic checks of the all-pairs filename-block audit."""

import csv
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import balanced_audit as audit


def _panel(seed, n=21, tied=False):
    rng = np.random.default_rng(seed)
    if tied:
        center = rng.choice([-0.25, 0.25], size=(n, 1, 16))
        return center * np.where(rng.random((n, 8, 16)) < 0.08, -1, 1)
    x = rng.normal(size=(n, 8, 16)) + 1.2 * rng.normal(size=(n, 1, 16))
    return x / np.linalg.norm(x, axis=2, keepdims=True)


def _reference(x, threshold):
    z = x.astype(np.float64).reshape(-1, x.shape[-1])
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    neg = []
    positives = {"same": [], "cross": []}
    for i, j in combinations(range(len(z)), 2):
        score = z[i] @ z[j]
        if i // 8 != j // 8:
            neg.append(score)
        else:
            positives["same" if i // 2 == j // 2 else "cross"].append(score)
    assert len(positives["same"]) == 4 * len(x)
    assert len(positives["cross"]) == 24 * len(x)
    neg = np.sort(neg)[::-1]
    if threshold is None:
        threshold = neg[len(neg) // 1000]
    expected = {"threshold": threshold, "fmr": np.mean(neg > threshold)}
    for label, scores in positives.items():
        expected["tar_" + label] = np.mean(np.array(scores) > threshold)
        fractions = np.array([np.mean(neg >= value) for value in scores])
        expected["log_" + label] = -np.log10(np.clip(fractions * 1000, 0.1, 1)).mean()
    return expected


@pytest.mark.parametrize("tied", [False, True])
def test_matches_every_unordered_pair_and_genuine_impostor_ranks(tied):
    x = _panel(637, tied=tied)
    for threshold in (None, 0.0):
        expected = _reference(x, threshold)
        got = audit.measure(x, threshold)
        assert got.keys() == expected.keys()
        for key in expected:
            assert_allclose(got[key], expected[key], atol=1e-14, rtol=0)


def test_all_ties_at_first_excluded_score_are_rejected():
    x = np.full((11, 8, 16), 0.25)
    got = audit.measure(x)
    assert got["threshold"] == 1
    assert all(value == 0 for key, value in got.items() if key != "threshold")


def test_output_uses_only_validation_threshold_and_each_panels_own_roc(
    tmp_path, monkeypatch
):
    shape = (11, 8, 16)
    monkeypatch.setattr(audit, "SHAPE", shape)
    monkeypatch.setattr(audit, "SEEDS", (42,))
    (tmp_path / "balanced").mkdir()
    (tmp_path / "score-a0").mkdir()
    val, test = (_panel(seed, n=11).astype(np.float32) for seed in (9, 14))
    np.savez(tmp_path / "balanced" / "seed-42.npz", test=test, val=val)
    expected = {}
    for name, width in (("graph", 12), ("wccn", 9)):
        head = CompactHead(np.eye(16, width), np.zeros(16))
        head.save(tmp_path / "score-a0" / f"42-{name}.npz")
        ref = _reference(head.encode(val), None)
        expected[name, "val"] = ref
        expected[name, "test"] = _reference(head.encode(test), ref["threshold"])
    out = tmp_path / "audit.csv"
    audit.run(tmp_path, out)
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    for row in rows:
        assert row["seed"] == "42"
        for key, value in expected[row["method"], row["split"]].items():
            assert_allclose(float(row[key]), value, atol=1e-14, rtol=0)
    with pytest.raises(FileExistsError):
        audit.run(tmp_path, out)
