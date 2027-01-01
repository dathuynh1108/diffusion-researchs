"""Independent dense rank and false-acceptance comparisons."""

import numpy as np
import pytest

from face.studies import channel_tail as tail


def fixture():
    x = np.random.default_rng(571).uniform(-0.8, 0.8, (11, 11, 20))
    same = np.eye(11, dtype=bool)
    x[same] = np.linspace(0.74, 0.9, 220).reshape(11, 20)
    return x


def test_overlap_and_both_types_of_genuine_flips():
    x = fixture()
    g, n = tail.split_scores(x)
    k = len(n) // 1000
    expected = np.sort(n)[-k - 1]
    y = x.copy()
    y[0, 0, 0] = 0.95
    y[-1, -1, -1] = 0.5
    impostors = n.copy()
    order = np.argsort(impostors)
    impostors[order[0]], impostors[order[-1]] = (
        impostors[order[-1]],
        impostors[order[0]],
    )
    y[~np.eye(11, dtype=bool)] = impostors.reshape(-1, 20)
    row = tail.compare(x, y)
    assert row["matched_cut"] == expected
    assert row["matched_top_fa"] == pytest.approx(np.sort(n)[-k:].mean())
    assert row["matched_bottom20"] == pytest.approx(np.sort(g)[:44].mean())
    assert row["matched_tp"] == row["channel_tp"] == (g > expected).sum()
    assert row["lost"] == row["rescued"] == 1
    assert row["fa_overlap"] == k - 1
    assert row["fa_replaced"] == 1
    assert row["fa_symmetric_difference"] == 2


def test_hybrids_are_scale_dependent_but_native_roc_is_not():
    x = fixture()
    y = x * 0.8
    row = tail.compare(x, y)
    g, n = tail.split_scores(x)
    ranks = (n[None, :] >= g[:, None]).sum(1)
    assert row["matched_log_tar"] == pytest.approx(
        -np.log10(np.clip(1000 * ranks / len(n), 0.1, 1)).mean()
    )
    assert row["delta_log_tar"] == 0
    assert row["shapley_genuine"] < 0 < row["shapley_impostor"]
    assert row["shapley_genuine"] + row["shapley_impostor"] == pytest.approx(0)
    y[0, 0, :] = 0.95
    changed = tail.compare(x, y)
    assert changed["shapley_genuine"] + changed["shapley_impostor"] == pytest.approx(
        changed["delta_log_tar"]
    )


def test_tie_in_negatives_fails_closed_and_positive_equal_to_cut_is_rejected():
    with pytest.raises(ValueError, match="tie"):
        tail.operating_point(np.ones(10), np.ones(2000))
    stats, _, _ = tail.operating_point(np.full(10, 998.0), np.arange(1000.0))
    assert stats["tp"] == 0
