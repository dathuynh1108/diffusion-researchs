"""Check the synthetic stress, validation lock, and fixed-threshold uncertainty."""

import numpy as np
import pytest

from face.studies import (
    camera_scores,
    pose_transfer,
    quality_muct,
)
from face.studies import pose_mobile as mobile


def test_resize_then_one_pass_and_ordered_replay(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    crops = np.random.default_rng(32).integers(0, 256, (2, 2, 5, 112, 112, 3), np.uint8)
    resized = mobile._resize(crops, 16)
    expected = cv2.resize(crops[1, 0, 3], (16, 16), interpolation=cv2.INTER_AREA)
    expected = cv2.resize(expected, (112, 112), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(resized[1, 0, 3], expected)
    seen = []

    def encode(_session, batch):
        seen.append(len(batch))
        return np.repeat(batch[:, 0, 0, :1], 512, axis=1).astype(np.float32)

    monkeypatch.setattr(mobile.camera_mobile, "_encode", encode)
    z = mobile._encode(None, resized)
    assert seen == [16, 4]
    np.testing.assert_array_equal(z[..., 0], resized[..., 0, 0, 0])
    assert mobile._replay(z, z)["max_l2"] == 0
    with pytest.raises(ValueError, match="replay"):
        mobile._replay(z, z[::-1])


def test_only_raw_dev_selects_nearest_target_and_reuses_vectors(monkeypatch):
    dev = np.zeros((69, 2, 5, 8))
    sizes = []

    def resize(x, size):
        assert x is dev
        sizes.append(size)
        return x + size

    def stratum(scores, weights, _):
        assert weights.shape == (1, 69) and weights.min() == weights.max() == 1
        return {
            "log_tar": [{12: 0.12, 16: 0.54, 24: 0.76, 32: 0.95}[int(scores.mean())]]
        }

    monkeypatch.setattr(mobile, "_resize", resize)
    monkeypatch.setattr(mobile, "_encode", lambda _, x: x)
    monkeypatch.setattr(camera_scores, "_scores", lambda x: x)
    monkeypatch.setattr(camera_scores, "_stratum", stratum)
    size, selected, rows = mobile._select(None, dev)
    assert sizes == [12, 16, 24, 32] and size == 16
    np.testing.assert_array_equal(selected, dev + 16)
    assert [r["selected"] for r in rows] == [0, 1, 0, 0]


def test_paired_identity_draws_fixed_cut_and_training_reflections_only():
    rng = np.random.default_rng(804)
    train, flip, dev = rng.normal(size=(3, 12, 2, 5, 16))
    check = rng.normal(size=(23, 2, 5, 16))
    weights = camera_scores._draws(12, 23, 17, 7902, 5)[1]
    rows, effect = mobile._evaluate(16, train, flip, dev, check, weights)
    scores = {r["method"]: r for r in rows}
    assert set(scores) == {"raw", "wccn", "augmented"}
    draws = {}
    for name, model in pose_transfer.heads(train, flip, False):
        if name not in scores:
            continue
        s = camera_scores._scores(model.encode(mobile._unit(dev)))
        neg = s[~np.eye(len(dev), dtype=bool)].ravel()
        cut = np.sort(neg)[::-1][len(neg) // 1000]
        assert scores[name]["cut"] == pytest.approx(cut)
        t = camera_scores._scores(model.encode(mobile._unit(check)))
        rates = camera_scores._stratum(t, weights, np.full(len(weights), cut))
        draws[name] = np.stack([rates[k] for k in quality_muct.METRICS])
    for k, v in quality_muct._summary(draws["augmented"] - draws["wccn"]).items():
        assert effect[k] == pytest.approx(v)
    other, _ = mobile._evaluate(16, train, -flip, dev, check, weights)
    for r in other:
        if r["method"] != "augmented":
            assert r == scores[r["method"]]
