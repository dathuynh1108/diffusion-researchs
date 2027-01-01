"""Check that the transferred strength, camera pairs and validation cuts stay fixed."""

import numpy as np
import pytest
import torch

from face.studies import channel_backbones as study


def test_extraction_augments_fitting_rows_in_split_order_only(monkeypatch):
    pixels = np.random.default_rng(42).integers(
        0, 256, (5, 10, 112, 112, 3), dtype=np.uint8
    )
    fit = np.array([3, 1])
    seen = []

    def stream(model, rgb, device):
        seen.append(rgb)
        return {"z": rgb[:, :, 0, 0], "u11": rgb[:, :, 1, 2]}

    def check(*args):
        return {f"cpu_{key}_max_relative_l2": 0 for key in study.KEYS}

    monkeypatch.setattr(study.layers, "_stream", stream)
    monkeypatch.setattr(study.layers, "_cpu_replay", check)
    data, _ = study._extract(torch.nn.Identity(), pixels, fit, "cpu")
    assert set(data) == {"z", "u11", "extra_z", "extra_u11"}
    np.testing.assert_array_equal(seen[0], pixels)
    for i, key in enumerate(("flip", "zoom")):
        expected = study.pose_augment.transform(pixels[fit], key)
        np.testing.assert_array_equal(seen[i + 1], expected)
        np.testing.assert_array_equal(data["extra_z"][:, i], expected[:, :, 0, 0])


def test_check_vectors_cannot_change_fit_or_calibration(monkeypatch):
    rng = np.random.default_rng(45)
    train, val, test = splits = np.split(rng.permutation(36), [12, 24])
    z = study._unit(rng.normal(size=(36, 10, 8)))
    u = rng.normal(size=z.shape)
    extra = (
        study._unit(rng.normal(size=(12, 2, 10, 8))),
        rng.normal(size=(12, 2, 10, 8)),
    )
    weights = study.camera_scores._draws(12, 12, 12, 8103, 5)[1]
    monkeypatch.setattr(study.channel, "GRID", ())
    before = list(study._evaluate((z, u), extra, splits, weights))
    z[test] = study._unit(rng.normal(size=z[test].shape))
    u[test] *= -2
    after = list(study._evaluate((z, u), extra, splits, weights))
    assert [r["method"] for r, _ in before] == ["matched", "channel"]
    for (a, _), (b, _) in zip(before, after, strict=True):
        assert a["strength"] == b["strength"] == 100
        assert a["genuine"] == len(test) * 25
        assert a["impostors"] == len(test) * (len(test) - 1) * 25
        for k in ("cut", "strict", "val_log_tar"):
            assert a[k] == b[k]
        model = study.channel.fit(
            np.concatenate((z[train, None], extra[0]), axis=1),
            np.concatenate((u[train, None], extra[1]), axis=1),
            a["method"],
        )
        scores = study.camera_scores._scores(
            model.encode(z[val], u[val], 100).reshape(12, 2, 5, 8)
        )
        np.testing.assert_allclose(
            study.channel.calibrate(scores), [a["val_log_tar"], a["cut"], a["strict"]]
        )


def test_seed_average_inside_the_paired_draw():
    base = np.random.default_rng(4).random((4, len(study.channel.MEASURES), 21))
    delta = np.array([-0.1, 0.1, 0.2, 0.2])[:, None, None]
    scores, effect = study._summaries("U", {"matched": base, "channel": base + delta})
    assert len(scores) == 2
    assert effect["positive_seeds"] == 3
    for key in ("log_tar", "log_tar_low", "log_tar_high"):
        assert effect[key] == pytest.approx(0.1)
