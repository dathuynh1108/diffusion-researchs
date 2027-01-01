"""One-pass CPU export, NumPy reference and provenance on a toy channel model."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from face.artifacts import Embedding
from face.studies import channel_export as export


class _Thin(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, ::49]


def _encoder():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(419)
        encoder = nn.Sequential(
            *(nn.Identity() for _ in range(6)),
            nn.Conv2d(3, 128, 1, stride=4),
            nn.ReLU(),
            nn.Conv2d(128, 256, 1, stride=2),
            nn.ReLU(),
            nn.Conv2d(256, 512, 1, stride=2),
            nn.BatchNorm2d(512),
            nn.Flatten(),
            _Thin(),
        )
        return Embedding(encoder).eval()


def _params():
    rng = np.random.default_rng(123)
    return {
        "B": rng.normal(size=(512, 512)) / 80,
        "mu_z": rng.normal(size=512) / 10,
        "mu_u": rng.normal(size=512) / 10,
        "matrix": np.diag(np.linspace(0.4, 1, 512)),
    }


@pytest.mark.parametrize(
    "fault", ["matrix", "center", "dtype", "cut", "nan", "missing"]
)
def test_head_contract(tmp_path, fault):
    params = dict(**_params(), cut=np.array(0.4))
    if fault == "matrix":
        params["B"] = params["B"][:-1]
    elif fault == "center":
        params["mu_u"] = params["mu_u"][:, None]
    elif fault == "dtype":
        params["matrix"] = params["matrix"].astype(np.float32)
    elif fault == "cut":
        params["cut"] = np.array(2.0)
    elif fault == "nan":
        params["mu_z"][0] = np.nan
    else:
        del params["B"]
    path = tmp_path / "head.npz"
    np.savez(path, **params)
    with pytest.raises(ValueError):
        export._head(path)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    checkpoint = tmp_path / "graph_full/results/seed-42/A0/final.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"A0")
    encoder = _encoder()
    rng = np.random.default_rng(121)
    x = torch.tensor(rng.uniform(-1, 1, (20, 3, 112, 112)), dtype=torch.float32)
    params = _params()
    with torch.inference_mode():
        z = encoder(x).numpy().astype(float)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        u = encoder.encoder[:12](x).numpy().astype(float).mean((2, 3))
    predicted = (u - params["mu_u"]) @ params["B"]
    y = ((z - params["mu_z"]) - predicted) @ params["matrix"]
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    scores = export.camera_scores._scores(y.reshape(2, 2, 5, 512))
    cut = export.camera_scores._calibrate(scores, np.ones((1, 2), int))[0]
    path = tmp_path / "quality/channel-models/muct-42.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, **params, cut=cut)

    def load(folder, seed, arm):
        assert (folder, seed, arm) == (checkpoint.parent.parent, 42, "A0")
        return encoder

    monkeypatch.setattr(export.image_fit_data, "_encoder", load)
    monkeypatch.setattr(export, "_inputs", lambda *_: (x, z, u, "toy"))
    monkeypatch.setattr(export, "_selection_replay", lambda *_: {})
    return tmp_path, tmp_path / "out", path, x, y


def test_one_step_above_boundary_changes_only_an_impostor():
    reference = np.array([[[0.9], [0.5]], [[0.2], [0.8]]])
    actual = reference.copy()
    actual[0, 1, 0] = np.nextafter(0.5, 1.0)
    audit = export._at_cut(reference, actual, 0.5)
    assert audit["changed_impostors"] == audit["false_accepts"] == 1
    assert audit["changed_genuine"] == 0


def test_script_and_calibration(sample):
    root, out, _, x, y = sample
    audit = export.run(root, out)
    assert json.loads((out / "audit.json").read_text()) == audit
    assert audit["model_sha256"] == export.image_train.sha(out / export.MODEL)
    assert audit["calibration"]["people"] == 2
    assert audit["calibration"]["mps_cut"] == pytest.approx(audit["stored_cut"])
    assert audit["single_vs_cpu_numpy"]["max_l2"] < 1e-5
    with torch.inference_mode():
        loaded = torch.jit.load(str(out / export.MODEL), map_location="cpu").eval()
        assert "cut" not in loaded.state_dict()
        assert all(
            loaded.state_dict()[k].dtype == torch.float32 for k in export._SHAPES
        )
        np.testing.assert_allclose(loaded(x).numpy(), y, rtol=0, atol=1e-6)
        np.testing.assert_allclose(loaded(x[:1]).numpy(), y[:1], rtol=0, atol=1e-6)
        for bad in (x.to(torch.float64), x[:, :, :, :111], x[0]):
            with pytest.raises(torch.jit.Error, match="Expected FP32 RGB"):
                loaded(bad)
    with pytest.raises(FileExistsError):
        export.run(root, out)


def test_wrong_cut_blocks_publication(sample):
    root, out, path, _, _ = sample
    np.savez(path, **_params(), cut=np.array(-0.5))
    with pytest.raises(ValueError, match="cutoff"):
        export.run(root, out)
    assert not out.exists()


def test_feature_provenance_checked_before_inference(monkeypatch, tmp_path):
    source = tmp_path / "quality/layers/muct-42.npz"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"bad")
    pixels = np.zeros((1, 1), np.uint8)
    (tmp_path / "audit.csv").write_text(
        "panel,seed,device,checkpoint,features,rgb_sha256\n"
        "muct,42,mps,same,stale,irrelevant\n"
    )
    monkeypatch.setattr(export.transfer_features, "REPORT", tmp_path)
    monkeypatch.setattr(export.transfer_features, "_crops", lambda *_: pixels)
    with pytest.raises(ValueError, match="provenance"):
        export._inputs(tmp_path, "same")
