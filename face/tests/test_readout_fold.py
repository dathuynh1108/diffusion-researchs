import numpy as np
import pytest
import torch
from torch import nn

from face.artifacts import Embedding
from face.studies import readout_fold as study


@pytest.fixture
def model():
    bn = nn.BatchNorm1d(4, eps=0.02)
    fc = nn.Linear(12, 4)
    with torch.no_grad():
        fc.weight.copy_(torch.arange(48).reshape(4, 12) / 53 - 0.5)
        fc.bias.copy_(torch.arange(4) - 1)
        bn.running_mean.copy_(torch.tensor([0.2, -0.5, 0.7, 0.1]))
        bn.running_var.copy_(torch.tensor([0.2, 1.5, 0.7, 0.01]))
        bn.weight.copy_(torch.tensor([-0.5, 1.1, 0.0, 0.4]))
        bn.bias.copy_(torch.tensor([0.8, -0.3, 0.1, 0.7]))
    layers = [nn.AdaptiveAvgPool2d((2, 2))] + [nn.Identity() for _ in range(11)]
    return Embedding(nn.Sequential(*layers, nn.Flatten(), fc, bn)).eval()


def test_affine_matches_eval_batch_norm_before_unit_normalization(model):
    x = torch.linspace(-1, 1, 84).reshape(7, 3, 2, 2).double()
    model.double()
    expected = model.encoder[12:](x).detach().numpy()
    weight, bias = study.affine(model)
    assert weight.shape == (12, 4) and bias.shape == (4,)
    assert weight.dtype == bias.dtype == np.float64
    np.testing.assert_allclose(
        x.flatten(1).numpy() @ weight + bias, expected, atol=1e-12
    )
    np.testing.assert_allclose(model.encoder[12:](x).detach().numpy(), expected)


def test_fold_installs_absolute_readout_without_mutating_input(model):
    rng = np.random.default_rng(8187)
    weight = rng.normal(size=(12, 4))
    bias = rng.normal(size=4)
    image = torch.from_numpy(rng.normal(size=(3, 3, 112, 112))).float()
    original = model(image).detach().clone()
    model.train()
    folded = study.fold(model, weight, bias)
    assert model.training and not folded.training
    assert isinstance(folded.encoder[14], nn.Identity)
    assert isinstance(model.encoder[14], nn.BatchNorm1d)
    maps = model.encoder[:12](image).flatten(1).double()
    expected = maps @ torch.from_numpy(weight) + torch.from_numpy(bias)
    torch.testing.assert_close(folded.encoder(image), expected.float())
    torch.testing.assert_close(folded(image), nn.functional.normalize(expected.float()))
    torch.testing.assert_close(model.eval()(image), original)
    with pytest.raises(ValueError, match="shape"):
        study.fold(model, weight.T, bias)
    weight[0, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        study.fold(model, weight, bias)


@pytest.mark.parametrize("panel", ["muct", "fei"])
def test_audit_uses_only_first_eight_screened_fit_crops(
    model, panel, tmp_path, monkeypatch
):
    crops = np.zeros((4, 10, 112, 112, 3), dtype=np.uint8)
    crops[2, :8] = np.arange(1, 9)[:, None, None, None]
    if panel == "muct":
        path = tmp_path / "multiview/muct/crops.npy"
        crops = crops.reshape(4, 2, 5, 112, 112, 3)
    else:
        path = tmp_path / "quality/fei-crops.npy"
    path.parent.mkdir(parents=True)
    np.save(path, crops)
    parts = ([2, 1], [3], [0])
    monkeypatch.setattr(study.channel_screen, "screen", lambda *_: (parts, {}))
    monkeypatch.setattr(study.image_fit_data, "_encoder", lambda *_: model)
    weight, bias = study.affine(model)
    errors = study.audit(tmp_path, panel, 42, weight, bias, "cpu")
    assert set(errors) == {"fold_cpu_l2", "fold_device_l2", "fold_cross_l2"}
    assert max(errors.values()) < 1e-5
    monkeypatch.setattr(study, "fold", lambda *_: model)
    with pytest.raises(ValueError, match="mismatch"):
        study.audit(tmp_path, panel, 42, weight, -bias, "cpu")
