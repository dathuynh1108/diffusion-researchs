"""Matched prefix, schedule and deterministic resume on synthetic patterns."""

from pathlib import Path

import pytest
import torch

from face.artifacts import load_snapshot
from face.data import build_data
from face.experiments import coefficient, read_config
from face.matched import branch, make_prefix
from face.residual_study import config, variants
from face.train import resume_training, train


def test_screen_has_matched_budget_and_no_changes_to_a0(tmp_path):
    base = config(tmp_path)
    plans = variants(base, 42)
    assert set(plans) == {"A0", "Residual", "Cosine"}
    assert base["train"]["epochs"] == 30
    assert base["graph"]["beta"] == 0.05
    for name, cfg in plans.items():
        assert cfg["seed"] == 42 and cfg["experiment"] == name
        for key in ("train", "model", "data", "eval"):
            assert cfg[key] == base[key]
        g = cfg["graph"]
        assert coefficient(g, 1, 149, 150) == 0
        assert coefficient(g, 3, 149, 150) == pytest.approx(0 if name == "A0" else 0.4)
    assert plans["Residual"]["graph"]["steps"] == [2, 3, 4]
    assert plans["Cosine"]["graph"]["steps"] == [1]
    base["train"]["k"] = 2
    with pytest.raises(ValueError):
        variants(base, 42)


@pytest.mark.parametrize("name", ["Residual", "Cosine"])
def test_branch_and_resumed_run_match_uninterrupted_run(tmp_path, name):
    base = read_config(
        Path(__file__).parents[1] / "configs" / "synthetic.json",
        [
            "train.epochs=4",
            "train.batches_per_epoch=2",
            "graph.start_epoch=1",
            "graph.warmup_epochs=1",
            "model.dimension=16",
        ],
    )
    plans = variants(base, 42)
    device = torch.device("cpu")
    data = build_data(base["data"], 123)
    prefix = tmp_path / "warmup"
    make_prefix(plans["A0"], prefix, device, data)
    dest = tmp_path / name
    branch(plans[name], prefix, dest, device, data)
    saved = load_snapshot(dest / "last.pt")
    trial = tmp_path / "independent"
    train(plans[name], trial, device, data=data, end_epoch=2)
    resume_training(trial / "last.pt", device)
    actual = load_snapshot(trial / "last.pt")
    for k in ("epoch", "best_eer", "encoder", "head", "optimizer", "scheduler", "scaler"):
        torch.testing.assert_close(saved[k], actual[k], rtol=0, atol=0)
