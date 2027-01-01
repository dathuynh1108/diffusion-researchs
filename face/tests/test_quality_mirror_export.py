"""Synthetic CPU replay and alignment tests for the one-encoder mirror package."""

import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from face.studies import quality_mirror_export as export


class _Patch(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x[:, 0, :16, :32].flatten(1), dim=1)


def _images():
    generator = torch.Generator().manual_seed(88)
    return torch.rand(16, 3, 112, 112, generator=generator) * 2 - 1


def test_originals_and_horizontal_flips_in_one_call():
    x = _images()
    axis = np.eye(512)[0]
    model = export.Mirror(_Patch(), axis).eval()
    calls = []
    model.encoder.register_forward_pre_hook(lambda _, args: calls.append(args[0]))
    actual = model(x)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], torch.cat((x, x.flip(-1))))
    raw = _Patch()(x).numpy()
    reverse = _Patch()(x.flip(-1)).numpy()
    expected = export.quality_mirror.encode(raw[None], reverse[None], axis)[0]
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=2e-7)


def test_antipodal_and_invalid_directions():
    with pytest.raises(ValueError, match="unit 512"):
        export.Mirror(_Patch(), np.zeros(512))
    model = torch.jit.script(export.Mirror(_Patch(), np.eye(512)[0]))
    x = _images()[:2]
    x[1, :, :, -32:] = -x[1, :, :, :32].flip(-1)
    with pytest.raises(torch.jit.Error, match="Antipodal"):
        model(x)
    with pytest.raises(torch.jit.Error, match="finite unit"):
        model(torch.zeros_like(x))
    with pytest.raises(torch.jit.Error, match="FP32"):
        model(x.double())


def test_floor_changes_only_low_radius_weights():
    x = _images()
    x[0, :, :, -32:] = x[0, :, :, :32].flip(-1)
    axis = np.eye(512)[0]
    old = export.Mirror(_Patch(), axis)
    new = torch.jit.script(export.MedianMirror(_Patch(), axis, 0.85))
    torch.testing.assert_close(old.naive(x), new.naive(x))
    torch.testing.assert_close(old(x)[0], new(x)[0])
    assert not torch.allclose(old(x)[1:], new(x)[1:])
    d = old.naive(x)[1:]
    b = 0.5 * 0.85**2
    expected = F.normalize(b * d + np.sqrt(1 - b**2) * old.axis, dim=1)
    torch.testing.assert_close(new(x)[1:], expected)
    for invalid in (0, -1, 1.01, np.nan):
        with pytest.raises(ValueError, match="median radius"):
            export.MedianMirror(_Patch(), axis, invalid)


@pytest.mark.parametrize("calibration", [None, "mirror", "part5"])
@pytest.mark.parametrize("wrong_sign", [False, True])
def test_reload_and_independent_cold_directions(
    tmp_path, monkeypatch, wrong_sign, calibration
):
    x = _images()
    original = tmp_path / "graph_full"
    path = original / "results/seed-42/A0/final.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"synthetic A0")
    (original / "fit").mkdir()
    train = np.eye(512, dtype=np.float32)[None, 1:]
    np.save(original / "fit/seed-42.npy", train)
    axis = export.quality_mirror.least_axis(train)

    def encoder(base, seed, arm):
        assert (base, seed, arm) == (path.parent.parent, 42, "A0")
        return _Patch()

    def sample(work, sha):
        assert work == tmp_path / "quality"
        assert sha == export.image_train.sha(path)
        return x, _Patch()(x).numpy()

    def panel_data(runs, seed, panel):
        assert calibration is not None
        assert (runs, seed, panel) == (tmp_path, 42, calibration)
        # Median of the two radii is 0.8. Squaring before taking it would differ.
        a = np.array([[[1.0, 0.0], [1.0, 0.0]]])
        cos = 2 * np.square([0.65, 0.95]) - 1
        b = np.stack([cos, np.sqrt(1 - cos**2)], axis=1)[None]
        return (a, b), object()

    monkeypatch.setattr(export.quality_limit, "panel_data", panel_data)
    monkeypatch.setattr(export.image_fit_data, "_encoder", encoder)
    monkeypatch.setattr(export.quality_export, "_sample", sample)
    monkeypatch.setattr(
        export.quality_mirror, "axis", lambda *_: -axis if wrong_sign else axis
    )
    out = tmp_path / "published"
    if wrong_sign:
        with pytest.raises(ValueError, match="reference vectors"):
            export.run(tmp_path, out, calibration)
        assert not out.exists() and not list(tmp_path.glob(".mirror-export-*"))
        return
    audit = export.run(tmp_path, out, calibration)
    assert {p.name for p in out.iterdir()} == {export.MODEL, "audit.json"}
    assert audit == json.loads((out / "audit.json").read_text())
    assert audit["model_sha256"] == export.image_train.sha(out / export.MODEL)
    assert audit["pairs"] == 120
    assert audit["vs_cold_recompute"]["max_l2"] < 1e-6
    assert audit["horizontal_flip"]["max_cosine_error"] < 1e-6
    assert audit["forward_latency"]["trials_per_method"] == 24
    loaded = torch.jit.load(str(out / export.MODEL))
    if calibration is None:
        assert "calibration" not in audit and audit["weight"] == "0.5*r^2"
        assert not hasattr(loaded, "floor")
    else:
        assert audit["calibration"] == {
            "panel": calibration,
            "split": "val",
            "images": 2,
            "quantile": 0.5,
            "floor": pytest.approx(0.8),
        }
        assert loaded.floor == pytest.approx(0.8)
    torch.testing.assert_close(loaded(x[:3]), loaded(x)[:3])
    torch.testing.assert_close(
        loaded.naive(x), F.normalize(_Patch()(x) + _Patch()(x.flip(-1)), dim=1)
    )
    with pytest.raises(FileExistsError):
        export.run(tmp_path, out)
