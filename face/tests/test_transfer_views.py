"""Synthetic checks for a development-only augmentation-budget comparison."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_transfer, transfer_views
from face.studies.quality_alignment import _unit


def test_alternating_owner_and_image_order():
    shape = (69, 2, 5, 3)
    mask = transfer_views._balanced(np.ones(shape), np.zeros(shape))
    np.testing.assert_array_equal(mask.sum(axis=1), 1)
    np.testing.assert_array_equal(mask.sum(axis=(1, 2)), 5)
    np.testing.assert_array_equal(mask[:-1] + mask[1:], 1)
    np.testing.assert_array_equal(
        mask.reshape(69, 10, 3)[:, :-1] + mask.reshape(69, 10, 3)[:, 1:], 1
    )
    with pytest.raises(ValueError, match="corresponding"):
        transfer_views._balanced(mask, mask[:68])


def test_exact_pooled_covariances_center_and_matching_baselines():
    rng = np.random.default_rng(29)
    x = _unit(rng.normal(size=(8, 2, 5, 11)))
    extra = {key: _unit(rng.normal(size=x.shape)) for key in transfer_views.EXTRA}
    f, z = extra["flip"], extra["zoom"]
    reference = {
        "wccn": [],
        "flip": [f],
        "zoom": [z],
        "balanced": [transfer_views._balanced(f, z)],
        "flip_zoom": [f, z],
        "all": list(extra.values()),
    }
    for key, n, center, scatter in transfer_views._scatters(x, extra):
        views = [x, *reference[key]]
        assert n == 10 * len(views)
        np.testing.assert_allclose(center, x.mean((0, 1, 2)))
        pooled = np.concatenate(views, axis=1).reshape(8, n, 11)
        expected = sum(np.cov(owner, rowvar=False) for owner in pooled)
        np.testing.assert_allclose(scatter, expected / np.trace(expected), atol=1e-12)
        if key == "flip":
            np.testing.assert_allclose(
                scatter, pose_transfer.flipped_scatter(x, f), atol=1e-12
            )


def test_selects_mean_per_method_and_requires_complete_seed_grid():
    rows = []
    for seed in range(42, 46):
        for name in ("wccn", "flip"):
            for strength in (10, 30):
                value = 0.1 if name == "wccn" else 0.4
                if name == "flip" and strength == 30:
                    value = 0.8 if seed != 44 else 0.1
                rows.append(
                    {
                        "seed": seed,
                        "method": name,
                        "strength": strength,
                        "log_tar": value,
                    }
                )
    means, best = transfer_views._select(rows)
    assert len(means) == 4 and len(best) == 2
    assert best[0]["strength"] == 10 and best[1]["strength"] == 30
    assert best[1]["gain_vs_wccn"] == pytest.approx(0.525)
    assert best[1]["positive_seeds_vs_wccn"] == 3
    with pytest.raises(ValueError, match="four"):
        transfer_views._select(rows[:-1])


def test_run_never_scores_check_owners(tmp_path, monkeypatch):
    rng = np.random.default_rng(610)
    x = _unit(rng.normal(size=(276, 2, 5, 8)))
    _, check = camera_scores.split(np.arange(len(x)))
    x[check] = np.nan
    extra = {key: _unit(rng.normal(size=(69, 2, 5, 8))) for key in transfer_views.EXTRA}
    monkeypatch.setattr(transfer_views.camera_study, "_panel", lambda *args: x)
    monkeypatch.setattr(transfer_views, "_read", lambda path: extra)
    tables = {}
    monkeypatch.setattr(
        transfer_views.metric_study,
        "_save",
        lambda path, rows: tables.update({path.name: rows}),
    )
    transfer_views.run(tmp_path, tmp_path / "reports")
    assert len(tables["best.csv"]) == 6 and len(tables["validation.csv"]) == 150
    assert all(np.isfinite(row["log_tar"]) for row in tables["validation.csv"])


def test_cache_rejects_missing_or_extra_fields(tmp_path):
    archive = tmp_path / "seed.npz"
    np.savez(archive, flip=np.ones(3))
    with pytest.raises(ValueError, match="four"):
        transfer_views._read(archive)
    np.savez(archive, **{k: np.ones(3) for k in transfer_views.EXTRA})
    with pytest.raises(ValueError, match="unit"):
        transfer_views._read(archive)
