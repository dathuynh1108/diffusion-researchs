"""Screened development assignments, fixed score rules and split-level wins."""

import numpy as np
import pytest

from face.studies import channel_addback as probe
from face.studies import channel_resplit, image_train
from face.studies import channel_transfer as ct
from face.studies.quality_alignment import _unit


@pytest.mark.parametrize("panel", ("muct", "fei"))
def test_screen_only_drops_rows_without_reassignment(panel):
    train, val, test = ct.split(panel)
    dev = np.r_[train, val]
    parts = (train[1:], val[1:] if panel == "muct" else val, test[1:])
    kept = np.r_[parts[0], parts[1]]
    splits = list(probe._splits(panel, parts))
    assert len(splits) == 10
    for (i, a, b), (j, x, y) in zip(
        splits, channel_resplit._splits(panel), strict=True
    ):
        assert i == j
        np.testing.assert_array_equal(a, [k for k in x if dev[k] in kept])
        np.testing.assert_array_equal(b, [k for k in y if dev[k] in kept])
        assert not np.intersect1d(a, b).size
        assert not np.intersect1d(dev[np.r_[a, b]], test).size
        np.testing.assert_array_equal(np.sort(dev[np.r_[a, b]]), np.sort(kept))


@pytest.mark.parametrize("panel,sm,sc", (("muct", 100, 100), ("fei", 10, 30)))
def test_fixed_vector_and_score_addbacks_use_originals_only(panel, sm, sc):
    rng = np.random.default_rng(8124)
    u = rng.normal(size=(24, 3, 10, 8)) + 1.5
    z = _unit(0.3 * u + rng.normal(size=u.shape))
    train, val = np.arange(12), np.arange(12, 23)
    z[val, 1:] = u[val, 1:] = np.nan
    z[-1] = u[-1] = np.nan
    actual = probe._scores(panel, z, u, train, val)
    matched = ct.fit(z[train], u[train], "matched")
    channel = ct.fit(z[train], u[train], "channel")
    vz, vu = z[val, 0], u[val, 0]
    p = (vu - u[train, 0].mean((0, 1))) @ channel.B
    restored = (vz - z[train, 0].mean((0, 1)) - 0.9 * p) @ channel.matrix(sc)

    def cosine(x):
        unit = x / np.linalg.norm(x, axis=-1, keepdims=True)
        dot = np.einsum("nid,mjd->nmij", unit[:, :5], unit[:, 5:])
        return dot.reshape(len(val), len(val), 25)

    m = cosine(matched.encode(vz, vu, sm))
    c = cosine(channel.encode(vz, vu, sc))
    np.testing.assert_allclose(actual["matched"], m, atol=1e-12)
    np.testing.assert_allclose(actual["channel"], c, atol=1e-12)
    np.testing.assert_allclose(actual["vector_addback"], cosine(restored), atol=1e-12)
    np.testing.assert_allclose(
        actual["prediction_mix"], 0.9 * c + 0.1 * cosine(p), atol=1e-12
    )
    np.testing.assert_allclose(actual["matched_mix"], 0.9 * c + 0.1 * m, atol=1e-12)


def test_aggregate_counts_winning_splits_after_averaging_seeds():
    points = [
        {
            "split": split,
            "seed": seed,
            "method": method,
            "log_tar": 0.5
            + ((split - 5 + seed - 43.5) / 32 if method == "prediction_mix" else 0),
        }
        for split in range(1, 11)
        for seed in image_train.SEEDS
        for method in probe.Method
    ]
    effects, summary = probe._aggregate("fei", points[::-1])
    mix = next(row for row in summary if row["method"] == "prediction_mix")
    expected = np.arange(-4, 6) / 32
    actual = [row["delta"] for row in effects if row["method"] == "prediction_mix"]
    np.testing.assert_array_equal(actual, expected)
    assert mix["wins"] == 5
    assert mix["log_tar"] == 0.5 + expected.mean()
    assert mix["mean_delta"] == expected.mean()
    assert mix["median_delta"] == np.median(expected)
    with pytest.raises(ValueError, match="one observation"):
        probe._aggregate("fei", points[:-1] + [points[0]])
