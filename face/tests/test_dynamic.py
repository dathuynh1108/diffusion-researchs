"""Epoch schedule and checkpoint compatibility on offline CPU fixtures."""

import json
import math
from pathlib import Path

import pytest
import torch

import face.train as training
from face.artifacts import load_snapshot
from face.data import build_data
from face.experiments import EXPERIMENTS, coefficient, read_config, resolve
from face.matched import branch, make_prefix

SYNTHETIC = Path(__file__).parents[1] / "configs" / "synthetic.json"
BASE = ["train.epochs=9", "graph.start_epoch=1", "graph.warmup_epochs=1"]
DECAY = ["graph.decay_start_epoch=4", "graph.decay_end_epoch=7"]


def test_legacy_config_and_arcface_prefix_remain_identical():
    legacy = read_config(SYNTHETIC, BASE)
    dynamic = read_config(SYNTHETIC, [*BASE, *DECAY, "graph.conditional_multiplier=10"])
    assert json.dumps(resolve(legacy, "A0", 42)) == json.dumps(resolve(dynamic, "A0", 42))
    for name in EXPERIMENTS:
        graph = resolve(legacy, name, 42)["graph"]
        assert "conditional_multiplier" not in graph
        assert not any(key.startswith("decay_") for key in graph)
        assert [coefficient(graph, e, b, 2) for e in range(9) for b in range(2)] == [
            0,
            0,
            graph["beta"] / 2,
            *([graph["beta"]] * 15),
        ]


@pytest.mark.parametrize("floor", [0.0, 0.2])
def test_decay_is_epoch_based_after_the_batch_ramp(floor):
    cfg = read_config(SYNTHETIC, [*BASE, *DECAY, f"graph.decay_floor_ratio={floor}"])
    graph = resolve(cfg, "A7", 7)["graph"]
    beta = graph["beta"]
    assert [coefficient(graph, 1, b, 2) for b in range(2)] == [beta / 2, beta]
    expected = [1, 1]
    expected += [floor + (1 - floor) * (1 + math.cos(i * math.pi / 4)) / 2 for i in (1, 2, 3)]
    expected += [floor, floor]
    for epoch, ratio in enumerate(expected, start=2):
        for batch in (0, 1):
            assert coefficient(graph, epoch, batch, 2) == pytest.approx(beta * ratio)


def test_zero_tail_never_builds_a_graph(monkeypatch):
    graph = resolve(read_config(SYNTHETIC, [*BASE, *DECAY]), "A3", 7)["graph"]
    monkeypatch.setattr(training, "auxiliary", lambda *_: pytest.fail("unexpected graph"))
    z = torch.randn(4, 8, requires_grad=True)
    base = z.square().sum()
    beta = coefficient(graph, 7, 0, 2)
    loss, stats = training.objective(z, torch.arange(4), base, graph, beta)
    assert beta == 0 and loss is base and "auxiliary" not in stats


@pytest.mark.parametrize(
    "options",
    [
        [DECAY[0]],
        [DECAY[1]],
        ["graph.decay_floor_ratio=0.2"],
        [*DECAY, "graph.beta=0"],
        [*DECAY, "graph.decay_start_epoch=2"],
        [*DECAY, "graph.decay_start_epoch=7"],
        [*DECAY, "graph.decay_end_epoch=9"],
        [*DECAY, "graph.decay_end_epoch=7.5"],
        [*DECAY, "graph.decay_start_epoch=true"],
        [*DECAY, "graph.decay_floor_ratio=-0.2"],
        [*DECAY, "graph.decay_floor_ratio=1"],
        ["graph.conditional_multiplier=-1"],
        ["graph.conditional_multiplier=true"],
    ],
)
def test_invalid_optional_settings_are_rejected(options):
    with pytest.raises(ValueError):
        read_config(SYNTHETIC, [*BASE, *options])


def test_only_hard_a5_can_amplify_the_conditional_term():
    cfg = read_config(SYNTHETIC, ["graph.conditional_multiplier=10"])
    hard = resolve(cfg, "A5", 42)["graph"]
    assert hard["gamma"] == 0 and hard["conditional_multiplier"] == 10
    for name in set(EXPERIMENTS) - {"A0", "A5"}:
        with pytest.raises(ValueError, match="hard teacher A5"):
            resolve(cfg, name, 42)


def test_resume_mid_decay_matches_branch_from_baseline(tmp_path):
    cpu = torch.device("cpu")
    cfg = read_config(
        SYNTHETIC,
        [
            "train.p=2",
            "train.k=3",
            "train.epochs=5",
            "train.batches_per_epoch=1",
            "model.dimension=8",
            "graph.start_epoch=1",
            "graph.decay_start_epoch=2",
            "graph.decay_end_epoch=4",
            "graph.conditional_multiplier=10",
        ],
    )
    data = build_data(cfg["data"], cfg["data"]["seed"])
    prefix, fork, resumed = tmp_path / "prefix", tmp_path / "fork", tmp_path / "resumed"
    make_prefix(resolve(cfg, "A0", 7), prefix, cpu, data)
    run = resolve(cfg, "A5", 7)
    branch(run, prefix, fork, cpu, data)
    training.train(run, resumed, cpu, data=data, end_epoch=3)
    training.resume_training(resumed / "last.pt", cpu)
    full = load_snapshot(fork / "last.pt")
    actual = load_snapshot(resumed / "last.pt")
    assert full["config"] == actual["config"] == run
    for key in ("encoder", "head", "optimizer", "scheduler", "best_eer"):
        torch.testing.assert_close(full[key], actual[key], rtol=0, atol=0)
    tail = json.loads((resumed / "epoch-0005.json").read_text())["train"]
    assert tail["beta"] == 0 and "auxiliary" not in tail
