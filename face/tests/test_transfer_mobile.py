"""Ground the ordered MobileFaceNet cache and development-only augmentation grid."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_transfer, transfer_views
from face.studies import transfer_mobile as mobile


def test_cache_alignment_light_camera_and_reflections(monkeypatch):
    pixels = np.zeros((3, 2, 5, 112, 112, 3), np.uint8)
    codes = np.arange(30).reshape(3, 2, 5)
    pixels[..., 0, 0, 0] = codes
    pixels[..., 0, -1, 0] = codes + 30
    pixels[..., 3, 3, 0] = codes + 60

    def encode(_session, batch):
        return np.eye(512, dtype=np.float32)[batch[:, 0, 0, 0]]

    monkeypatch.setattr(mobile.camera_mobile, "_encode", encode)
    views, maximum = mobile._extract(None, pixels)
    assert maximum == 0
    for i, key in enumerate(mobile.VIEWS):
        np.testing.assert_array_equal(views[key].argmax(-1), codes + 30 * i)
    original = mobile.pose_mobile._encode
    monkeypatch.setattr(
        mobile.pose_mobile, "_encode", lambda s, x: original(s, x)[::-1]
    )
    with pytest.raises(ValueError, match="Singleton"):
        mobile._extract(None, pixels)


def test_fit_reproduces_one_pass_scatter_and_shared_grid():
    rng = np.random.default_rng(650)
    data = {k: rng.normal(size=(17, 2, 5, 12)) for k in mobile.VIEWS}
    models = {(k, s): (n, h) for k, n, s, h in mobile._models(data)}
    ordinary = dict(pose_transfer.heads(data["orig"], data["flip"], False))
    for method, ref in (("raw", "raw"), ("wccn", "wccn"), ("flip", "augmented")):
        _, model = models[method, 0 if method == "raw" else 100]
        np.testing.assert_allclose(model.matrix, ordinary[ref].matrix, atol=1e-7)
        np.testing.assert_array_equal(model.offset, ordinary[ref].offset)
    extra = {**data, "shift": data["orig"], "brightness": data["orig"]}
    for key, n, center, cov in transfer_views._scatters(data["orig"], extra):
        if key == "all":
            continue
        for strength in (0.1, 1, 3, *transfer_views.GRID):
            count, model = models[key, strength]
            assert count == n
            expected = pose_transfer.head(cov, center, strength)
            np.testing.assert_array_equal(model.matrix, expected.matrix)
            np.testing.assert_array_equal(model.offset, expected.offset)


def test_screen_never_scores_check_or_transformed_dev(monkeypatch):
    rng = np.random.default_rng(61)
    data = {k: rng.normal(size=(276, 2, 5, 12)) for k in mobile.VIEWS}
    monkeypatch.setattr(mobile, "GRID", (30, 100))
    original = list(mobile._screen("clean", data))
    development, check = camera_scores.split(np.arange(276))
    for key, panel in data.items():
        panel[check] = np.nan
        if key != "orig":
            panel[development[69:]] = np.nan
    assert list(mobile._screen("clean", data)) == original
    assert len(original) == 11
    assert {r["fit_views_per_owner"] for r in original} == {0, 10, 20, 30}


def test_reject_changed_cache(tmp_path):
    root = tmp_path / "quality/mobile-views"
    root.mkdir(parents=True)
    (root / "clean.npz").write_bytes(b"changed")
    (tmp_path / "audit.csv").write_text(
        "panel,sha256\nclean,original\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="changed"):
        mobile.run(tmp_path, tmp_path)
