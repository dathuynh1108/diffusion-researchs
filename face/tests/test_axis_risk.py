"""Per-template ROC against explicit pooled column order statistics."""

import numpy as np
import pytest

from face.studies.axis_risk import Conditional


def _explicit(scores, far):
    probes, n, _ = scores.shape
    mask = np.empty((probes, n), dtype=bool)
    false_accepts = 0
    budget = int(far * (probes * (n - 1)))
    for j in range(n):
        impostors = np.delete(scores[:, :, j], j, axis=1).ravel()
        threshold = np.sort(impostors)[::-1][budget]
        mask[:, j] = scores[:, j, j] > threshold
        false_accepts += int((impostors > threshold).sum())
    return mask, false_accepts, budget


def _stream(scores, far):
    table = Conditional(scores.shape[1], probes=len(scores), far=far)
    for view in scores:
        table.add(view)
    return table.result()


@pytest.mark.parametrize("n, probes, far", [(2, 1, 0), (6, 8, 0.75), (13, 8, 1e-4), (137, 4, 0.03)])
def test_pooled_asymmetric_columns_match_full_sort(n, probes, far):
    rng = np.random.default_rng(791)
    scores = rng.integers(-20, 20, size=(probes, n, n))
    scores.flags.writeable = False
    expected, count, budget = _explicit(scores, far)
    actual, fa, cap = _stream(scores, far)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.bool_
    assert (fa, cap) == (count, budget)
    assert isinstance(fa, int) and isinstance(cap, int)


def test_first_excluded_ties_are_rejected_in_both_classes():
    # Each column allows two impostors. Only one exceeds 3 in column zero.
    scores = np.array([[[3, 6], [4, 4]], [[4, 5], [3, 3]], [[2, 3], [3, 5]]])
    mask, fa, budget = _stream(scores, 0.75)
    np.testing.assert_array_equal(mask, [[False, True], [True, False], [False, True]])
    assert (fa, budget) == (3, 2)


def test_template_constant_offsets_preserve_every_genuine_decision():
    rng = np.random.default_rng(781)
    scores = rng.normal(size=(8, 17, 17))
    offsets = rng.normal(size=17)
    mask, count, budget = _stream(scores, 0.05)
    shifted, fa, cap = _stream(scores + offsets, 0.05)
    np.testing.assert_array_equal(shifted, mask)
    assert (fa, cap) == (count, budget)


def test_one_input_buffer_can_be_reused_and_invalid_views_do_not_change_state():
    table = Conditional(130, probes=2, far=0.01)
    buffer = np.eye(130)
    table.add(buffer)
    buffer.fill(10.0)
    buffer[-1, -1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        table.add(buffer)
    with pytest.raises(ValueError, match="Missing"):
        table.result()
    buffer.fill(0)
    table.add(buffer)
    buffer.fill(-10)
    mask, count, budget = table.result()
    assert mask[0].all() and not mask[1].any()
    assert (count, budget) == (0, 2)
    with pytest.raises(ValueError, match="Too many"):
        table.add(buffer)


@pytest.mark.parametrize("kwargs", [{"n": 1}, {"n": 4, "probes": 0}, {"n": 3, "far": 1}])
def test_invalid_budget_or_roster(kwargs):
    with pytest.raises(ValueError):
        Conditional(**kwargs)
