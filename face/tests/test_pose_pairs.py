import numpy as np
import pytest

from face.studies.pose_pairs import _cutoffs, measure, summarize


def sample():
    # The anchor has cosine 0.9/0.7 to FF and 0.4/0.2 to FP examples.
    x = np.array([1, 0.9, 0.7, 0.4, 0.2])
    z = np.stack((x, np.sqrt(1 - x**2)), axis=1).astype(np.float32)
    y = np.zeros((2, 10, 700), dtype=bool)
    y[:, :, :350] = True
    pairs = np.zeros((*y.shape, 2), dtype=int)
    pairs[..., 1] = np.where(y, 1, 2) + 2 * np.arange(2)[:, None, None]
    return z, pairs, y


def test_fold_cutoffs_and_transfer_direction():
    rows = measure(*sample())
    assert len(rows) == 20
    assert [r["fold"] for r in rows] == list(range(1, 11)) * 2
    ff, fp = summarize(rows)
    assert (ff["protocol"], fp["protocol"]) == ("cfp_ff", "cfp_fp")
    for r in (ff, fp):
        assert r["genuine"] == r["impostors"] == r["true_accepts"] == 3500
        assert r["accuracy"] == r["far01_tar"] == 1
        assert r["accuracy_sd"] == r["far01_false_accepts"] == 0
        assert r["transfer_accuracy"] == 0.5
    assert ff["threshold"] == fp["transfer_threshold"] == pytest.approx(0.8)
    assert fp["threshold"] == ff["transfer_threshold"] == pytest.approx(0.3)
    assert ff["transfer_tar"] == ff["transfer_far"] == 1
    assert fp["transfer_tar"] == fp["transfer_far"] == 0
    assert ff["genuine_median"] == pytest.approx(0.9)
    assert fp["impostor_median"] == pytest.approx(0.2)


def test_neither_protocol_leaks_the_held_fold_into_calibration():
    z, pairs, y = sample()
    baseline = measure(z, pairs, y)
    pairs[:, 3] = pairs[:, 3, ::-1].copy()
    changed = measure(z, pairs, y)
    for index in (3, 13):
        for cutoff in ("threshold", "far01_threshold", "transfer_threshold"):
            assert changed[index][cutoff] == baseline[index][cutoff]
        assert changed[index]["accuracy"] == 0
    for row in summarize(changed):
        assert row["accuracy"] == 0.9
        assert row["accuracy_sd"] == pytest.approx(np.sqrt(0.1))


def test_training_optimum_breaks_ties_toward_fewer_accepts():
    # Both one and three acceptances maximize accuracy.
    threshold, _ = _cutoffs(np.array([0.1, 0.4, 0.2, 0.3]), np.array([0, 1, 1, 0], bool))
    assert threshold == pytest.approx(0.35)
    threshold, _ = _cutoffs(np.ones(4), np.array([1, 1, 0, 0], bool))
    assert threshold > 1


def test_training_far_budget_rejects_boundary_ties():
    labels = np.repeat([False, True], 3150)
    scores = np.linspace(1, -1, 6300)
    assert np.sum(scores[~labels] >= _cutoffs(scores, labels)[1]) == 31
    scores[29:33] = scores[29]
    assert np.sum(scores[~labels] >= _cutoffs(scores, labels)[1]) == 29


def test_malformed_inputs_are_rejected():
    z, pairs, y = sample()
    with pytest.raises(ValueError, match="unit"):
        measure(z * 2, pairs, y)
    with pytest.raises(ValueError, match="folds"):
        measure(z, pairs, y[:, :9])
    with pytest.raises(ValueError, match="indices"):
        measure(z, pairs - 1, y)
    rows = measure(z, pairs, y)
    with pytest.raises(ValueError, match="distinct folds"):
        summarize(rows[:-1] + [rows[0]])
