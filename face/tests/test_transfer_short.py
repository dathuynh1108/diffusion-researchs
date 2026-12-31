"""CPU checks for the development-only continuation and its paired ROC."""

import numpy as np
import torch

from face.metrics import _rates, _score
from face.studies import transfer_short as short


def test_training_batches_repeat_and_keep_endpoint_and_support_views_distinct():
    indices = np.stack(list(short.batches()))
    np.testing.assert_array_equal(indices, list(short.batches()))
    assert indices.shape == (short.STEPS, 16, 24)
    assert 0 <= indices.min() and indices.max() < 1400 * 32
    subjects = indices // 32
    assert np.all(subjects == subjects[:, :, :1])
    for group, views in zip(subjects, indices, strict=True):
        assert np.unique(group[:, 0]).size == 16
        assert np.unique(views).size == 16 * 24


def test_development_split_is_reproducible_exhaustive_and_identity_disjoint():
    indices = short.development_indices()
    np.testing.assert_array_equal(indices, short.development_indices())
    assert indices.shape == (2, 1500)
    np.testing.assert_array_equal(np.sort(indices.ravel()), np.arange(3000))
    cal, test = indices // 10
    assert np.intersect1d(cal, test).size == 0
    assert np.unique(cal).size == np.unique(test).size == 150


def _arms():
    # 24 identities x 2 views give 1,104 impostors and a budget of one.
    # Four impostors tie at 0.6. All four must be rejected on calibration.
    basis = torch.eye(28, dtype=torch.float64)
    cal = basis[:24].repeat_interleave(2, dim=0)
    cal[2:4] = 3 * basis[0] + 4 * basis[1]
    dev = cal.clone()
    dev[7] = 3 * basis[3] + 4 * basis[24]  # genuine tie at 0.6
    dev[9] = 4 * basis[4] + 3 * basis[25]  # genuine tie at 0.8
    worse = dev.clone()
    worse[13] = basis[26]
    worse[14:16] = basis[8]  # four false accepts
    strict = cal.clone()
    strict[2:4] = 4 * basis[0] + 3 * basis[1]
    return {
        "A0": (cal, dev),
        "repeat_A0": (cal.clone(), dev.clone()),
        "centroid": (strict, dev),
        "hard": (cal, worse),
        "rewired": (strict, worse),
    }


def _reference(pair, labels, draws):
    cal, dev = (_score((x, y), max_pairs=2000)[0] for x, y in zip(pair, labels, strict=True))
    thresholds, _ = _rates(cal, [0.001])
    _, [observed] = _rates(dev, None, thresholds)
    _, [ranking] = _rates(dev, [0.001])
    rng = np.random.default_rng(short.SEED + 2)
    sampled = []
    for _ in range(draws):
        cutoffs, _ = _rates(cal, [0.001], rng=rng)
        _, [row] = _rates(dev, None, cutoffs, rng=rng)
        sampled.append((row["tar"], row["far"]))
    return thresholds[0], observed, ranking, np.array(sampled)


def test_evaluate_matches_exhaustive_calibration_ties_and_paired_differences():
    labels = torch.arange(48).reshape(2, 24).repeat_interleave(2, dim=1)
    outputs = _arms()
    draws = 64
    rows, contrasts = short.evaluate(outputs, labels.numpy(), draws=draws)
    assert len(rows) == len(outputs)
    samples = {}
    for row in rows:
        name = row["method"]
        threshold, observed, rank, samples[name] = _reference(outputs[name], labels, draws)
        assert row["threshold"] == threshold
        assert (row["genuine_pairs"], row["impostor_pairs"]) == (24, 1104)
        for metric, expected in observed.items():
            assert row[metric] == expected
        for key in ("tar", "far"):
            assert row["ranking_" + key] == rank[key]

    by_method = {row["method"]: row for row in rows}
    assert by_method["A0"]["threshold"] == np.nextafter(0.6, np.inf)
    assert by_method["A0"]["true_accepts"] == 23
    assert by_method["A0"]["false_accepts"] == 0
    assert by_method["centroid"]["true_accepts"] == 22
    assert by_method["hard"]["false_accepts"] == 4
    assert by_method["hard"]["ranking_far"] == 0

    pairs = {(r["method"], r["control"]): r for r in contrasts}
    assert len(pairs) == len(contrasts) == 4 * (len(outputs) - 1)
    assert set(pairs) == {
        (name, control)
        for name in outputs
        for control in ("A0", "hard", "centroid", "rewired")
        if name != control
    }
    for (name, control), row in pairs.items():
        low, high = np.quantile(samples[name] - samples[control], [0.025, 0.975], axis=0)
        for j, key in enumerate(("tar", "far")):
            assert row["delta_" + key] == by_method[name][key] - by_method[control][key]
            assert row["low_" + key] == low[j]
            assert row["high_" + key] == high[j]
    assert pairs["hard", "A0"]["delta_tar"] < 0 < pairs["hard", "A0"]["delta_far"]
    for key, value in pairs["repeat_A0", "A0"].items():
        if key not in ("method", "control"):
            assert value == 0
