"""Synthetic history files only, with no images, checkpoints or real runs."""

import csv
import json
import sys

import numpy as np
import pytest

from face.studies import image_curves as curves


def _document(arm, seed):
    history = []
    for epoch in range(1, 78):
        scale = 1 if epoch <= 2 else seed - 40
        row = {
            "epoch": epoch,
            "lr": 0.05,
            "updates": 150,
            "seconds": 12.8,
            "images_sec": 1500,
            "peak_bytes": 123456,
            "arc": 1.0,
            "aux": 0 if epoch <= 2 else 0.3,
            "loss": 1.01,
            "norm": 2.0,
            "clipped": 0.0,
            "conditional10": 0.01 * scale,
            "teacher_return2": 0.26,
            "teacher_return2_sd": 0.12,
            "teacher_return3": 0.11,
            "teacher_return3_sd": 0.05,
            "teacher_return4": 0.17,
            "teacher_return4_sd": 0.07,
            "a5_a3_relative": 0.21,
            "move_cut_relative": 0.33,
            "move_u_relative": 0.42,
            "a5_loss": scale + 1,
            "a5_a3_cos": 0.9 + 0.001 * epoch,
            "move_cut_cos": 0.99 - 0.0001 * epoch,
            "move_u_cos": 0.97 - 0.0005 * scale * epoch,
            "move_u_tv": 0.02,
            "move_cut_tv": 0.01,
            "student_return2": 0.22,
            "leak4": 0.45,
            "labels": ["hidden-person"],
            "path": "/hidden-location",
        }
        if epoch in (2, 10, 30, 50, 77):
            row["dev"] = {"genuine": 0.65, "cut": 0.5, "tar": 0.73}
        history.append(row)
    return {
        "format": "face-v1",
        "prefix": f"{seed:064x}",
        "gpu": "hidden-host",
        "config": {
            "experiment": arm,
            "seed": seed,
            "graph": {"start_epoch": 2},
            "train": {"epochs": 77, "batches_per_epoch": 150, "p": 16, "k": 8},
            "data": {"root": "/hidden-root"},
        },
        "history": history,
    }


@pytest.fixture
def run_tree(tmp_path):
    root = tmp_path / "results"
    for seed in (42, 43, 44, 45):
        for arm in ("A0", "Move", "Cut", "U", "A5v2"):
            path = root / f"seed-{seed}" / arm / "history.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(_document(arm, seed)))
    return root


def test_cli_outputs_only_allowed_counts_and_diagnostics(
    tmp_path, run_tree, monkeypatch
):
    pytest.importorskip("matplotlib")
    out = tmp_path / "report"
    monkeypatch.setattr(
        sys, "argv", ["curves", "--root", str(run_tree), "--out", str(out)]
    )
    curves.main()
    assert {p.name for p in out.iterdir()} == {"curves.csv", "curves.png"}
    assert (out / "curves.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    text = (out / "curves.csv").read_text()
    assert "hidden" not in text and "labels" not in text and "gpu" not in text
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == 4 * 5 * 77
    assert sum(int(row["shared_prefix"]) for row in rows) == 40
    assert sum(bool(row["dev_tar"]) for row in rows) == 100
    assert (
        sum(
            int(row["updates"])
            for row in rows
            if row["shared_prefix"] == "0" or row["arm"] == "A0"
        )
        == 4 * (2 + 5 * 75) * 150
    )
    assert rows[0]["images"] == "19200"
    assert rows[0]["dev_cut"] == ""
    assert rows[1]["dev_cut"] == "0.5"
    source = _document("A5v2", 45)["history"][-1]
    last = rows[-1]
    assert (last["seed"], last["arm"], last["epoch"]) == ("45", "A5v2", "77")
    for name in curves.METRICS:
        assert float(last[name]) == source[name]
    assert float(last["conditional_fraction"]) == pytest.approx(0.05 / 6)
    with pytest.raises(FileExistsError):
        curves.run(run_tree, out)


def test_every_training_probe_is_exported():
    import torch

    from face.studies.image_train import probe

    raw = torch.randn(16, 12, generator=torch.Generator().manual_seed(72))
    observations = probe(raw, torch.arange(4).repeat_interleave(4), 4)
    row = _document("Move", 42)["history"][2]
    row.update({k: float(v) for k, v in observations.items()})
    exported = curves._epoch(row, 42, "Move", 3)
    for key, value in observations.items():
        assert exported[key] == float(value)


def test_figure_uses_pooled_ratio_and_correct_arms(run_tree):
    pytest.importorskip("matplotlib")
    rows = curves.collect(run_tree)
    for row in rows:
        if row["arm"] != "Move":
            row["move_cut_cos"] = row["move_u_cos"] = 0
        if row["arm"] != "A5v2":
            row["conditional_fraction"] = row["a5_a3_cos"] = 0
    fig = curves.figure(rows)
    assert len(fig.axes) == 4
    assert fig.axes[0].get_yscale() == "log"
    expected = (
        3.5 / 4.5,
        0.9 + 0.001 * 77,
        0.99 - 0.0001 * 77,
        0.97 - 0.0005 * 3.5 * 77,
    )
    for ax, value in zip(fig.axes, expected, strict=True):
        assert len(ax.lines) == 5
        trace = ax.lines[-1]
        np.testing.assert_array_equal(trace.get_xdata(), np.arange(1, 78))
        assert trace.get_ydata()[-1] == pytest.approx(value)


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "seed",
        "arm",
        "digest",
        "other_prefix",
        "warmup",
        "epoch",
        "length",
        "nan",
        "return_missing",
        "relative_nan",
        "dev_inf",
        "zero",
        "dev_missing",
        "missing_key",
        "updates",
        "schedule",
    ],
)
def test_invalid_inputs_do_not_publish_partial_outputs(run_tree, tmp_path, problem):
    path = run_tree / "seed-42" / "Move" / "history.json"
    run = json.loads(path.read_text())
    history = run["history"]
    if problem == "missing":
        path.unlink()
    elif problem == "seed":
        run["config"]["seed"] = 45
    elif problem == "arm":
        run["config"]["experiment"] = "U"
    elif problem == "digest":
        run["prefix"] = "invalid"
    elif problem == "other_prefix":
        run["prefix"] = "f" * 64
    elif problem == "warmup":
        history[1]["dev"]["genuine"] += 0.001
    elif problem == "epoch":
        history[21]["epoch"] = 21
    elif problem == "length":
        history.pop()
    elif problem == "nan":
        history[7]["move_u_tv"] = float("nan")
    elif problem == "return_missing":
        del history[2]["teacher_return4_sd"]
    elif problem == "relative_nan":
        history[3]["move_cut_relative"] = float("nan")
    elif problem == "dev_inf":
        history[-1]["dev"]["tar"] = float("inf")
    elif problem == "zero":
        history[-1]["a5_loss"] = 0
    elif problem == "dev_missing":
        del history[-1]["dev"]
    elif problem == "missing_key":
        del history[-1]["arc"]
    elif problem == "updates":
        history[-1]["updates"] = 149
    elif problem == "schedule":
        run["config"]["train"]["epochs"] = 78
    if problem != "missing":
        path.write_text(json.dumps(run))
    out = tmp_path / "report"
    with pytest.raises(FileNotFoundError if problem == "missing" else ValueError):
        curves.run(run_tree, out)
    assert not out.exists()


def test_late_curves_require_the_same_first_thirty_epochs(run_tree, tmp_path):
    late = tmp_path / "late"
    for seed in curves.SEEDS:
        for arm in ("A3", "A0"):
            path = late / f"seed-{seed}" / arm / "history.json"
            path.parent.mkdir(parents=True)
            document = _document(arm, seed)
            document["history"][30]["arc"] = 2.0
            path.write_text(json.dumps(document))
    rows = curves.collect_late(run_tree, late)
    assert len(rows) == 4 * 2 * 47
    assert rows[0]["epoch"] == 31 and rows[0]["arc"] == 2.0
    assert rows[-1]["epoch"] == 77
    assert not any(row["shared_prefix"] for row in rows)
    document["history"][29]["arc"] = 2.0
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="epoch 30 prefix"):
        curves.collect_late(run_tree, late)
