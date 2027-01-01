"""CPU replay, independent mirror controls, and paired MUCT resampling."""

import csv

import numpy as np
import pytest
import torch

from face.studies import camera_scores, quality_mirror, quality_muct
from face.studies import quality_mirror_muct as study


class Corner(torch.nn.Module):
    def forward(self, x):
        assert x.device.type == "cpu" and not self.training
        codes = (x[:, 0, 0, 0] * 127.5 + 127.5).round().long()
        return torch.nn.functional.one_hot(codes, 512).float()


def test_mirror_rgb_width_order_and_saved_replay(monkeypatch, tmp_path):
    crops = np.zeros((2, 2, 5, 112, 112, 3), np.uint8)
    codes = np.arange(20).reshape(2, 2, 5)
    crops[..., 0, 0, 0] = codes
    crops[..., 0, -1, 0] = codes + 20
    saved = np.eye(512, dtype=np.float32)[codes]
    monkeypatch.setattr(study.image_train, "SEEDS", (42,))
    monkeypatch.setattr(study.image_train, "sha", lambda _: "hash")
    monkeypatch.setattr(study.camera_extract, "checked", lambda *_: crops)
    monkeypatch.setattr(study.image_fit_data, "_encoder", lambda *_: Corner())
    monkeypatch.setattr(study.camera_study, "_panel", lambda *_: saved)
    panels, audit = study._extract(tmp_path)
    for i, z in enumerate(panels[42]):
        np.testing.assert_array_equal(z.argmax(-1), codes.reshape(2, 10) + i * 20)
    assert audit[0]["flip_check_l2"] == audit[0]["max_l2"] == 0
    saved[:] = saved[::-1]
    with pytest.raises(ValueError, match="replay"):
        study._extract(tmp_path)


def toy(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(24, 10, 16)) + rng.normal(size=(24, 1, 16))
    return x, x + rng.normal(size=x.shape)


def test_controls_cannot_move_calibration_weights_into_evaluation():
    x, flip = toy(111)
    axis = np.eye(16)[0]
    cal, check = camera_scores.split(np.arange(len(x)))
    before = {k: v for k, v, _ in study._variants(x, flip, axis)}
    assert before["scores"].shape == (24, 2, 5, 32)
    flip[cal] *= -1
    for key, v, _ in study._variants(x, flip, axis):
        np.testing.assert_array_equal(v[check], before[key][check])
        if key == "shuffled":
            assert not np.allclose(v[cal], before[key][cal])


def test_paired_fixed_seeds_bootstrap_and_aggregate_output(tmp_path, monkeypatch):
    out = tmp_path / "result"
    axis = np.eye(16)[4]
    monkeypatch.setattr(quality_mirror, "axis", lambda *_: axis)
    panels = {s: toy(s) for s in study.image_train.SEEDS}
    audit = [{"seed": s} for s in panels]
    study._report(tmp_path, out, panels, audit, reps=11)
    with (out / "effects.csv").open() as f:
        effects = {(r["rhs"], r["stratum"]): r for r in csv.DictReader(f)}
    with (out / "scores.csv").open() as f:
        rows = {(r["method"], r["stratum"]): r for r in csv.DictReader(f)}
    assert set(effects) == {k for k in rows if k[0] != "angular"}
    assert {k[0] for k in rows} == {
        k for k, _, _ in quality_mirror.variants(*panels[42], axis)
    }
    draws = camera_scores._draws(12, 12, 11, 7843, 5)
    expected = []
    for x, flip in panels.values():
        z = quality_mirror.encode(x, flip, axis)
        d, r = quality_mirror.geometry(x, flip)
        shape = (24, 2, 5, 16)
        a = quality_muct._evaluate(z.reshape(shape), draws)
        b = quality_muct._evaluate((d / r).reshape(shape), draws, inverse=True)
        expected.append(a - b)
    for stratum, delta in zip(
        camera_scores.STRATA, np.mean(expected, axis=0), strict=True
    ):
        row = effects["inverse", stratum]
        assert row["lhs"] == "angular" and int(row["draws"]) == 11
        for metric, value in quality_muct._summary(delta).items():
            assert float(row[metric]) == pytest.approx(value)
    assert int(rows["scores", "cross"]["impostors"]) == 12 * 11 * 20
    with pytest.raises(FileExistsError):
        study.run(tmp_path, out)
