"""Verify the one-pass model, fit split and strict threshold replay on CPU."""

import json

import numpy as np
import pytest
import torch

from face.artifacts import Embedding
from face.studies import pose_export as export


def test_threshold_replay_counts_one_changed_impostor_column():
    # Two orthogonal people, five identical photos per side. Budget zero.
    x = np.repeat(np.eye(512)[:2], 10, axis=0)
    altered = x.copy()
    altered[15, :2] = [0.6, 0.8]
    result = export._replay(x, x, altered)
    assert result["genuine"] == result["impostors"] == 50
    assert result["mps_cut"] == 0
    assert result["cpu_numpy"]["changed_impostors_at_mps_cut"] == 0
    replay = result["torchscript_single"]
    assert replay["recalibrated_cut"] == pytest.approx(0.6)
    assert replay["changed_impostors_at_mps_cut"] == 5
    assert (
        replay["changed_genuine_at_mps_cut"]
        == replay["changed_after_recalibration"]
        == 0
    )


def test_refit_uses_only_training_people_and_checks_both_arrays(tmp_path, monkeypatch):
    rng = np.random.default_rng(883)
    raw, flip = rng.normal(size=(2, 139, 2, 5, 512)).astype(np.float32)
    fit, cal = np.arange(69), np.arange(69, 138)
    head = export.CompactHead(np.eye(512), np.zeros(512))

    def refit(x, y, both):
        assert both is False
        np.testing.assert_array_equal(x, raw[fit])
        np.testing.assert_array_equal(y, flip[fit])
        yield "augmented", head

    monkeypatch.setattr(export.pose_transfer, "heads", refit)
    monkeypatch.setattr(
        export.pose_transfer, "inputs", lambda *_: ((raw, flip), fit, cal)
    )
    for key in ("matrix", "offset"):
        matrix, offset = head.matrix.copy(), head.offset.copy()
        (matrix if key == "matrix" else offset).flat[0] += 0.01
        path = tmp_path / f"{key}.npz"
        export.CompactHead(matrix, offset).save(path)
        with pytest.raises(ValueError, match="training-only refit"):
            export._calibration(tmp_path, path)
    path = tmp_path / "matching.npz"
    head.save(path)
    # Holdout and calibration reflections must not enter the one-pass replay.
    flip[cal] = np.nan
    raw[-1] = np.nan
    colors = np.zeros((len(raw), 1, 1, 1, 1, 3), dtype=np.uint8)
    colors[:, 0, 0, 0, 0, 0] = np.arange(len(raw))
    colors[..., 2] = 255
    crops = np.broadcast_to(colors, (len(raw), 2, 5, 112, 112, 3))
    monkeypatch.setattr(export.camera_extract, "checked", lambda *_: crops)
    _, x, cache = export._calibration(tmp_path, path)
    assert x.shape == (690, 3, 112, 112) and x.dtype == torch.float32
    assert x[0, :, 0, 0].tolist() == pytest.approx([(69 - 127.5) / 127.5, -1, 1])
    np.testing.assert_array_equal(
        cache, head.encode(export._unit(raw[cal])).reshape(-1, 512)
    )
    cal[0] = fit[0]
    with pytest.raises(ValueError, match="disjoint"):
        export._calibration(tmp_path, path)


class _First512(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1)[:, :512]


@pytest.fixture
def sample(tmp_path, monkeypatch):
    checkpoint = tmp_path / "graph_full/results/seed-42/A0/final.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"toy")
    encoder = Embedding(_First512()).eval()

    def backbone(folder, seed, arm):
        assert (folder, seed, arm) == (checkpoint.parent.parent, 42, "A0")
        return encoder

    monkeypatch.setattr(export.image_fit_data, "_encoder", backbone)
    rng = np.random.default_rng(204)
    x = torch.from_numpy(rng.uniform(-1, 1, (30, 3, 112, 112)).astype(np.float32))
    path = tmp_path / "quality/pose-models/one-42.npz"
    path.parent.mkdir(parents=True)
    head = export.CompactHead(
        np.diag(np.linspace(0.2, 1, 512)), rng.normal(size=512) / 50
    )
    head.save(path)
    expected = head.encode(export._unit(encoder(x).numpy()))
    monkeypatch.setattr(export, "_calibration", lambda *_: (head, x, expected))
    return tmp_path, tmp_path / "export", x, expected


def test_saved_model_accepts_one_rgb_without_other_inputs(sample):
    root, out, x, expected = sample
    audit = export.run(root, out)
    assert audit == json.loads((out / "audit.json").read_text())
    model = out / export.MODEL
    assert audit["model_sha256"] == export.image_train.sha(model)
    assert audit["threshold_embedded"] is audit["flip_inference"] is False
    assert audit["calibration"]["people"] == 3
    assert audit["single_vs_mps_numpy"]["max_l2"] < 1e-5
    with torch.inference_mode():
        loaded = torch.jit.load(str(model), map_location="cpu").eval()
        assert set(loaded.state_dict()) == {"center", "projection"}
        np.testing.assert_allclose(
            loaded(x[:1]).numpy(), expected[:1], rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(loaded(x).numpy(), expected, rtol=0, atol=1e-6)
    with pytest.raises(FileExistsError):
        export.run(root, out)


def test_export_is_never_published_on_cache_disagreement(sample):
    root, out, _, expected = sample
    expected[0] *= -1
    with pytest.raises(ValueError, match="reference vectors"):
        export.run(root, out)
    assert not out.exists() and not list(root.glob(".pose-export-*"))
