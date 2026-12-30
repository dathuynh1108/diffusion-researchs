"""Small offline integration cases. No biometric data or pretrained weights required."""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

import face.train as training
from face.artifacts import export, inference_model, load_snapshot
from face.data import build_data
from face.evaluate import _summary, evaluate
from face.experiments import EXPERIMENTS, coefficient, read_config, resolve
from face.matched import branch, make_prefix

SYNTHETIC = Path(__file__).parents[1] / "configs" / "synthetic.json"
CPU = torch.device("cpu")


@pytest.fixture
def config():
    return read_config(
        SYNTHETIC, ["train.p=2", "train.k=3", "train.batches_per_epoch=1", "model.dimension=16"]
    )


def test_registry_and_schedule(config):
    config["graph"].update(start_epoch=1, warmup_epochs=1, weights=[0.1, 0.2, 0.3, 0.4])
    runs = [resolve(config, name, 11) for name in EXPERIMENTS]
    assert len(runs) == 8
    assert all(run["train"] == config["train"] and run["seed"] == 11 for run in runs)
    graphs = [run["graph"] for run in runs]
    assert [g["mode"] for g in graphs] == [
        "none",
        "supcon",
        "mass",
        "mass",
        "uniform",
        "align",
        "align",
        "direct",
    ]
    assert graphs[0]["beta"] == 0
    assert graphs[2]["steps"] == [1]
    assert graphs[3]["steps"] == graphs[4]["steps"] == graphs[5]["steps"] == [1, 2, 3, 4]
    assert graphs[5]["gamma"] == 0 and graphs[6]["gamma"] == 0.02
    assert graphs[7]["steps"] == [2, 3, 4]
    assert graphs[7]["weights"] == pytest.approx([2 / 9, 3 / 9, 4 / 9])
    assert coefficient(graphs[5], 0, 1, 2) == 0
    assert coefficient(graphs[5], 1, 0, 2) == config["graph"]["beta"] / 2
    assert coefficient(graphs[5], 1, 1, 2) == config["graph"]["beta"]


def test_invalid_sweeps_fail_before_training():
    with pytest.raises(ValueError, match="Unknown"):
        read_config(SYNTHETIC, ["graph.gama=0.1"])
    with pytest.raises(ValueError, match="soft teacher"):
        resolve(read_config(SYNTHETIC, ["graph.gamma=0"]), "A6", 1)
    with pytest.raises(ValueError, match="even steps"):
        resolve(read_config(SYNTHETIC, ["train.k=2", "graph.steps=[2,4]"]), "A7", 1)


def test_beta_zero_bypasses_graph_and_preserves_gradient(monkeypatch):
    def unexpected(*args):
        pytest.fail("The baseline must never build a graph")

    monkeypatch.setattr(training, "auxiliary", unexpected)
    raw = torch.randn(6, 4, requires_grad=True)
    base = raw.square().mean()
    loss, stats = training.objective(raw, torch.arange(6), base, {"mode": "align"}, 0.0)
    assert loss is base and "auxiliary" not in stats
    torch.testing.assert_close(torch.autograd.grad(loss, raw)[0], 2 * raw / raw.numel())


def test_deltas_pair_seeds_even_if_input_order_differs():
    def report(name, seed, eer, epsilon=0.25):
        return {
            "experiment": name,
            "seed": seed,
            "val": {"eer": eer},
            "graph": {"epsilon": epsilon},
            "operating_points": [],
        }

    runs = [report("A3", 1, 0.5), report("A3", 2, 0.2), report("A5", 2, 0.1)]
    assert "mean_delta_vs_A3" not in _summary(runs, "val")["A5"]["metrics"]["eer"]
    runs.append(report("A5", 1, 0.4))
    result = _summary(runs, "val")["A5"]["metrics"]["eer"]
    assert result["mean_delta_vs_A3"] == pytest.approx(-0.1)
    assert result["stdev_delta_vs_A3"] == pytest.approx(0)
    with pytest.raises(ValueError, match="graph configurations"):
        _summary([*runs, report("A5", 3, 0.1, epsilon=0.5)], "val")


def test_all_trials_to_report_and_standalone_export(config, tmp_path):
    config["train"]["epochs"] = 1
    paths = []
    for name in EXPERIMENTS:
        directory = tmp_path / name
        training.train(resolve(config, name, 1), directory, CPU)
        log = json.loads((directory / "epoch-0001.json").read_text())
        assert ("auxiliary" in log["train"]) == (name != "A0")
        assert "test" not in log["validation"]
        paths.append(directory / "best.pt")
    report = evaluate(paths, CPU, test=True)
    assert report["summary"].keys() == EXPERIMENTS.keys()
    assert all(run["test"]["genuine_pairs"] == 36 for run in report["runs"])
    assert "mean_delta_vs_A0" in report["summary"]["A5"]["metrics"]["eer"]
    json.dumps(report, allow_nan=False)

    output = tmp_path / "standalone.pt"
    export(paths[5], output)
    model = torch.jit.load(str(output)).eval()
    assert not any("head" in key for key in model.state_dict())
    images = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        result = model(images)
        torch.testing.assert_close(result, inference_model(load_snapshot(paths[5]))(images))
        torch.testing.assert_close(result.norm(dim=1), torch.ones(2))
    with pytest.raises(FileExistsError):
        export(paths[5], output)


def test_evaluate_relocated_folder_checks_fingerprints(config, tmp_path):
    root = tmp_path / "original"
    for label in range(4):
        folder = root / ("train" if label < 2 else "val") / str(label)
        folder.mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", (112, 112), (label * 60, index * 80, 120)).save(
                folder / f"{index}.png"
            )
    config["data"].update(kind="folder", root=str(root))
    config["train"]["epochs"] = 1
    training.train(resolve(config, "A0", 42), tmp_path / "run", CPU)
    checkpoints = [tmp_path / "run" / "best.pt"]
    expected = evaluate(checkpoints, CPU)
    moved = root.rename(tmp_path / "relocated")
    assert evaluate(checkpoints, CPU, data_root=moved) == expected
    Image.new("RGB", (112, 112), (13, 34, 56)).save(moved / "train" / "1" / "2.png")
    with pytest.raises(ValueError, match="train data changed"):
        evaluate(checkpoints, CPU, data_root=moved)


def test_resume_replays_next_epoch_after_stabilization(config, tmp_path, monkeypatch):
    config["data"]["flip"] = True
    config["graph"]["start_epoch"] = 1
    cfg = resolve(config, "A5", 7)
    full, partial = tmp_path / "full", tmp_path / "partial"
    training.train(cfg, full, CPU)
    original = training.save_snapshot

    def stop_after_one_epoch(path, state):
        original(path, state)
        if path.name == "last.pt":
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(training, "save_snapshot", stop_after_one_epoch)
        with pytest.raises(InterruptedError):
            training.train(cfg, partial, CPU)
    assert not (partial / "best.pt").exists()
    training.resume_training(partial / "last.pt", CPU)
    expected = load_snapshot(full / "last.pt")
    actual = load_snapshot(partial / "last.pt")
    for key in ("encoder", "head", "optimizer", "scheduler", "scaler"):
        torch.testing.assert_close(actual[key], expected[key])
    assert actual["epoch"] == 2
    assert load_snapshot(partial / "best.pt")["epoch"] == 2
    with pytest.raises(ValueError, match="finished"):
        training.resume_training(partial / "last.pt", CPU)


def test_matched_prefix_reproduces_baseline_and_treatment(config, tmp_path):
    config["train"]["epochs"] = 4
    config["graph"].update(start_epoch=2, warmup_epochs=1)
    config["data"]["flip"] = True
    data = build_data(config["data"], config["data"]["seed"])
    prefix = tmp_path / "prefix"
    make_prefix(resolve(config, "A0", 42), prefix, CPU, data)
    assert not (prefix / "best.pt").exists()
    for name in ["A0", "A5", "A7"]:
        cfg = resolve(config, name, 42)
        reference = tmp_path / f"reference-{name}"
        fork = tmp_path / f"fork-{name}"
        training.train(cfg, reference, CPU, data=data)
        branch(cfg, prefix, fork, CPU, data)
        a = load_snapshot(reference / "last.pt")
        b = load_snapshot(fork / "last.pt")
        for key in ("encoder", "head", "optimizer", "scheduler", "scaler", "best_eer"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        assert b["epoch"] == 4 and b["config"] == cfg
        for epoch in (1, 2):
            log = f"epoch-{epoch:04d}.json"
            assert (prefix / log).read_bytes() == (fork / log).read_bytes()
    with pytest.raises(ValueError, match="does not match"):
        branch(resolve(config, "A5", 43), prefix, tmp_path / "bad", CPU, data)
