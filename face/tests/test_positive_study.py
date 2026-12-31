"""Controls for the long positive weighting comparison."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from face.experiments import coefficient
from face.long_study import config
from face.losses import auxiliary
from face.positive_study import plans
from face.residual_study import variants

POOLED = {"mode": "pooled_positive", "epsilon": 0.25}


def test_long_controls_change_only_the_selector():
    root = Path("unused")
    design = plans(root, 43)
    controls = variants(config(root), 43)
    assert set(design) == {*controls, "Degree", "Pooled"}
    for name in controls:
        assert design[name] == controls[name]
    for name in ("Degree", "Pooled"):
        expected = deepcopy(controls["Cosine"])
        expected["experiment"] = name
        expected["graph"]["mode"] = "degree_residual" if name == "Degree" else "pooled_positive"
        assert design[name] == expected
    for name, run in design.items():
        assert run["seed"] == 43 and run["train"]["epochs"] == 77
        assert coefficient(run["graph"], 1, 149, 150) == 0
        assert coefficient(run["graph"], 76, 149, 150) == (0 if name == "A0" else 0.4)


def test_pool_matches_single_softmax_and_detached_gradient():
    rng = torch.Generator().manual_seed(7109)
    z = torch.randn(32, 15, dtype=torch.double, generator=rng, requires_grad=True)
    y = torch.arange(4).repeat_interleave(8)
    mask = (y[:, None] == y[None, :]).fill_diagonal_(False)
    unit = F.normalize(z)
    s = (unit @ unit.T)[mask]
    w = (1 / len(s) - (8 * s.detach()).softmax(0)).relu()
    expected = (w @ (1 - s)) / w.sum()
    actual, stats = auxiliary(z, y, POOLED)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, z), torch.autograd.grad(expected, z))
    assert stats["effective_pairs"].item() == pytest.approx(float(w.sum() ** 2 / w.square().sum()))
    assert all(not v.requires_grad for v in stats.values())


def test_pool_responds_to_between_identity_shift():
    # Construct PSD cosine matrices that differ only by an off-diagonal offset.
    x = torch.arange(8) // 4
    same = x[:, None] == x[None, :]
    base = torch.where(same, 0.9, 0.65).double()
    gram = torch.block_diag(base, base - 0.35).fill_diagonal_(1)
    z = torch.linalg.cholesky(gram)
    y = torch.arange(2).repeat_interleave(8)
    mask = (y[:, None] == y[None, :]).fill_diagonal_(False)
    s = gram[mask].view(2, -1)
    raw = (8 * s).exp()
    w = (1 - raw / raw.mean()).relu()
    assert float(w[1].sum() / w.sum()) == pytest.approx(0.7576, abs=1e-4)
    pooled, _ = auxiliary(z, y, POOLED)
    assert pooled == pytest.approx(float((w * (1 - s)).sum() / w.sum()))
    for mode in ("cosine_residual", "degree_residual", "residual"):
        loss, _ = auxiliary(z, y, {"mode": mode, "steps": [2, 3, 4]})
        assert loss == pytest.approx((0.35 + 0.70) / 2)


@pytest.mark.parametrize("groups", [[0], [0, 0, 1, 1], [0] * 8])
def test_empty_or_tied_pool(groups):
    z = torch.eye(len(groups), requires_grad=True)
    loss, stats = auxiliary(z, torch.tensor(groups), POOLED)
    assert loss.item() == 0 and stats["no_valid_batch"] == 1
    assert torch.autograd.grad(loss, z)[0].count_nonzero() == 0


def test_ineligible_groups_cannot_move_the_pool():
    z = torch.randn(9, 11, generator=torch.Generator().manual_seed(84))
    y = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3])
    a, _ = auxiliary(z, y, POOLED)
    b, _ = auxiliary(z[:6], y[:6], POOLED)
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("method", ["Degree", "Pooled"])
def test_restart_trial_after_one_auxiliary_epoch(method, tmp_path, monkeypatch):
    from face import positive_study as study
    from face.artifacts import load_snapshot, write_json
    from face.data import build_data
    from face.experiments import read_config
    from face.matched import make_prefix
    from face.train import train

    base = read_config(
        Path(__file__).parents[1] / "configs" / "synthetic.json",
        [
            "train.epochs=4",
            "train.batches_per_epoch=2",
            "graph.start_epoch=2",
            "graph.warmup_epochs=2",
            "model.dimension=16",
        ],
    )
    monkeypatch.setattr(study, "config", lambda _: base)
    arms = study.plans(tmp_path, 43)
    cfg = arms[method]
    data = build_data(base["data"], base["data"]["seed"])
    monkeypatch.setattr(study, "TRAINING", {k: v.fingerprint for k, v in data.items()})
    device = torch.device("cpu")
    prefix = tmp_path / "warmup"
    make_prefix(arms["A0"], prefix, device, data)
    marker = study.check_prefix(prefix, arms["A0"], device)
    direct = tmp_path / "full"
    study.run_arm(cfg, prefix, direct, device, data, marker)
    expected = load_snapshot(direct / "last.pt")
    other = tmp_path / "interrupted"
    train(cfg, other, device, data=data, end_epoch=3)
    write_json(other / "run.json", study.read(direct / "run.json"))
    with pytest.raises(ValueError, match="different prefix"):
        study.run_arm(cfg, prefix, other, device, data, {})
    study.run_arm(cfg, prefix, other, device, data, marker)
    study.run_arm(cfg, prefix, other, device, data, marker)
    actual = load_snapshot(other / "last.pt")
    for field in ("epoch", "encoder", "head", "optimizer", "scheduler", "scaler"):
        torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)
    info = study.read(prefix / "run.json")
    info["torch"] = "other version"
    write_json(prefix / "run.json", info)
    with pytest.raises(ValueError, match="runtime"):
        study.check_prefix(prefix, arms["A0"], device)
