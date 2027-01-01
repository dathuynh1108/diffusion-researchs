"""Synthetic training-image transformations and conditional transfer checks."""

import numpy as np
import pytest
from PIL import Image

from face.studies import camera_scores, pose_augment, pose_transfer, quality_muct
from face.studies.quality_alignment import _unit


def test_pixel_axes_rounding_and_exact_crop():
    rgb = np.random.default_rng(28).integers(
        256, size=(1, 10, 112, 112, 3), dtype=np.uint8
    )
    original = rgb.copy()
    shifted = pose_augment.transform(rgb, "shift")
    np.testing.assert_array_equal(shifted[:, :, :, 2:], rgb[:, :, :, :-2])
    np.testing.assert_array_equal(shifted[:, :, :, :2], rgb[:, :, :, [2, 1]])
    np.testing.assert_array_equal(
        pose_augment.transform(rgb, "flip"), rgb[:, :, :, ::-1]
    )
    expected = np.rint(rgb.astype(float) * 0.8).astype(np.uint8)
    np.testing.assert_array_equal(pose_augment.transform(rgb, "brightness"), expected)
    zoomed = pose_augment.transform(rgb, "zoom")
    for i in range(10):
        crop = Image.fromarray(rgb[0, i]).crop((3, 3, 109, 109))
        np.testing.assert_array_equal(
            zoomed[0, i], np.array(crop.resize((112, 112), Image.Resampling.BILINEAR))
        )
    np.testing.assert_array_equal(rgb, original)
    with pytest.raises(ValueError, match="ten"):
        pose_augment.transform(rgb[:, :9], "zoom")


def test_matched_wccn_center_and_strength():
    rng = np.random.default_rng(605)
    x = _unit(rng.normal(size=(10, 2, 5, 12)))
    extra = {
        key: _unit(rng.normal(size=x.shape))
        for key in ("flip", *pose_augment.ALTERNATIVES)
    }
    models = pose_augment._heads(x, extra)
    assert set(models) == {"wccn", *extra}
    for key, views in extra.items():
        scatter = pose_transfer.flipped_scatter(x, views)
        expected = pose_transfer.head(scatter, x.mean(axis=(0, 1, 2)), 100)
        np.testing.assert_allclose(models[key].matrix, expected.matrix, atol=1e-6)
        np.testing.assert_array_equal(models[key].offset, models["wccn"].offset)


def test_rank_only_alternatives_average_seeds_and_keep_validation_cuts():
    rng = np.random.default_rng(113)
    x = _unit(rng.normal(size=(18, 2, 5, 12)))
    y = _unit(rng.normal(size=(18, 2, 5, 12)))
    model = pose_transfer.head(np.eye(12), np.zeros(12), 100)
    rows = pose_augment._screen({"flip": model}, x)
    reference = camera_scores._scores(model.encode(x))
    off = ~np.eye(len(x), dtype=bool)
    neg = np.sort(reference[off].ravel())[::-1]
    assert rows["flip"]["cut"] == neg[len(neg) // 1000]
    validation = {}
    for seed, shift in enumerate((0.6, 0.2, 0.2, 0.2)):
        values = {
            "flip": 0.99,
            "wccn": 0.96,
            "shift": shift,
            "zoom": 0.4,
            "brightness": 0.3,
        }
        validation[seed] = {
            k: {"log_tar": v, "cut": rows["flip"]["cut"]} for k, v in values.items()
        }
    choice, means = pose_augment._select(validation)
    assert choice == "zoom" and means["shift"] == pytest.approx(0.3)
    # Any attempt to encode rejected candidates at check time would fail.
    pairs = {k: (y, {"zoom": model, "flip": model}) for k in validation}
    weights = camera_scores._draws(18, 18, 12, 7902, 5)[1]
    samples = pose_augment._check(pairs, validation, choice, weights)
    assert set(samples) == {"zoom", "flip"}
    assert samples["flip"].shape == (4, len(quality_muct.METRICS), 13)
    np.testing.assert_array_equal(samples["zoom"], samples["flip"])
    scores = camera_scores._scores(model.encode(y))
    accepted = scores > rows["flip"]["cut"]
    assert samples["zoom"][0, 1, 0] == pytest.approx(accepted[~off].mean())
    assert samples["zoom"][0, 2, 0] == pytest.approx(accepted[off].mean())
    with pytest.raises(ValueError, match="non-flip"):
        pose_augment._check(pairs, validation, "flip", weights)
