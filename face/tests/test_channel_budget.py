"""Fixed five-view fit, transferred calibration and paired seed contrasts."""

import numpy as np
import pytest

from face.studies import camera_scores, metric_head, pose_transfer, transfer_views
from face.studies import channel_budget as budget
from face.studies.quality_alignment import _unit


def test_direct_fit_all_fifty_views_and_cutoffs_independent_of_check():
    rng = np.random.default_rng(953)
    train, cal, check = rng.normal(size=(3, 17, 2, 5, 16))
    extra = {k: rng.normal(size=train.shape) for k in transfer_views.EXTRA}
    matrix, info = budget._all(train, extra, cal, check)
    assert info["strength"] == 300
    flat = np.concatenate(
        [_unit(x).reshape(17, 10, 16) for x in [train, *extra.values()]], axis=1
    )
    assert flat.shape == (17, 50, 16)
    center = _unit(train).mean((0, 1, 2))
    head = pose_transfer.head(
        metric_head._unit_trace(metric_head._within(flat)), center, 300
    )
    expected = camera_scores._scores(head.encode(_unit(check)))
    np.testing.assert_allclose(matrix, expected, atol=1e-13, rtol=0)
    scores = camera_scores._scores(head.encode(_unit(cal)))
    neg = -np.sort(-scores[~np.eye(17, dtype=bool)].ravel())
    assert info["cut"] == neg[len(neg) // 1000]
    assert info["strict"] == neg[len(neg) // 2000]
    assert info == budget._all(train, extra, cal, check[::-1])[1]


def test_differences_pair_draws_then_average_four_seeds():
    rng = np.random.default_rng(112)
    arrays = {k: rng.normal(size=(4, 6, 91)) for k in ("channel", "matched", "all")}
    rows = list(budget._effects(arrays))
    assert len(rows) == 3
    for row in rows:
        delta = arrays[row["lhs"]][:, 0] - arrays[row["rhs"]][:, 0]
        assert row["positive_seeds"] == (delta[:, 0] > 0).sum()
        assert row["log_tar"] == pytest.approx(delta[:, 0].mean())
        np.testing.assert_allclose(
            [row["log_tar_low"], row["log_tar_high"]],
            np.quantile(delta.mean(axis=0)[1:], [0.025, 0.975]),
        )


def test_reject_strength_drift_before_opening_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        budget.prior,
        "row",
        lambda *a, **kw: {"strength": 100, "fit_views_per_owner": 50},
    )
    with pytest.raises(AssertionError):
        budget.run(tmp_path, tmp_path / "out")
