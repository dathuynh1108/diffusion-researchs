"""Synthetic CPU tests for the fixed epoch-77 scorer and its paired intervals."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from face.metrics import verify
from face.studies import positive_eval as ev
from face.studies import prepare_confirm


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-study")
    design = ev.plans(root / "old-data-directory", 43)

    def save(name, epochs, cfg, **extra):
        directory = root / name / "seed-43"
        directory.mkdir(parents=True)
        shared = {"config": cfg, "fingerprints": ev.TRAINING, "world_size": 1, "amp_enabled": False}
        run = dict(
            **shared,
            **extra,
            samples={"train": 44800, "val": 3000},
            eligible_ids=1400,
            excluded_ids=0,
            excluded_images=0,
            graph_scope="per-rank",
            rank_ids_disjoint=True,
            device="cpu",
            torch="synthetic",
            cuda=None,
            numpy="synthetic",
            python="synthetic",
        )
        (directory / "run.json").write_text(json.dumps(run))
        for i in range(1, epochs + 1):
            record = {
                "epoch": i,
                "train": {"loss": 1.0},
                "validation": {"val": {"eer": 0.1}},
                "best_eer": 0.1 if i > 2 else None,
            }
            (directory / f"epoch-{i:04d}.json").write_text(json.dumps(record))
        state = dict(
            **shared,
            format="face-v1",
            encoder={"x": torch.ones(1)},
            epoch=epochs,
            scheduler={"T_max": 77, "last_epoch": epochs},
            best_eer=record["best_eer"],
        )
        torch.save(state, directory / "last.pt")
        return directory

    prefix = save("warmup", 2, design["A0"])
    marker = {"epochs": 2, "sha256": hashlib.sha256((prefix / "last.pt").read_bytes()).hexdigest()}
    (prefix / "ready.json").write_text(json.dumps(marker))
    for method in ev.ARMS:
        save(method, 77, design[method], shared_arcface_prefix=marker)
    return root


@pytest.mark.parametrize(
    ("file", "key", "bad"),
    [
        ("run.json", "shared_arcface_prefix.sha256", "changed"),
        ("run.json", "config.graph.beta", 0),
        ("run.json", "config.train.epochs", 30),
        ("run.json", "samples.train", 44799),
        ("run.json", "fingerprints.val", "unexpected"),
        ("run.json", "device", "different"),
        ("run.json", "torch", "different"),
        ("epoch-0077.json", "validation.test", {}),
        ("epoch-0038.json", "train.loss", float("nan")),
    ],
)
def test_reject_before_opening_panel(study, monkeypatch, tmp_path, file, key, bad):
    monkeypatch.chdir(tmp_path)
    read = ev.read

    def changed(path):
        record = read(path)
        if path == study / "Pooled" / "seed-43" / file:
            part = record
            *parents, last = key.split(".")
            for k in parents:
                part = part[k]
            part[last] = bad
        return record

    monkeypatch.setattr(ev, "read", changed)
    monkeypatch.setattr(ev, "load_panel", lambda _: pytest.fail("Premature panel access"))
    with pytest.raises(ValueError):
        ev.score(study, 43, "confirm", "cpu", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("bad", ["prefix", "endpoint", "scheduler", "warmup_log"])
def test_tampered_artifacts(study, monkeypatch, tmp_path, bad):
    monkeypatch.chdir(tmp_path)
    for method in ("warmup", "A0"):
        shutil.copytree(study / method, tmp_path / method)
    if bad == "warmup_log":
        (tmp_path / "A0" / "seed-43" / "epoch-0001.json").write_bytes(b"changed")
    else:
        name = "warmup" if bad == "prefix" else "A0"
        target = tmp_path / name / "seed-43" / "last.pt"
        state = torch.load(target, map_location="cpu", weights_only=True)
        if bad == "scheduler":
            state["scheduler"]["T_max"] = 30
        else:
            state["epoch"] = 1
        torch.save(state, target)
    with pytest.raises(ValueError):
        ev.checkpoints(tmp_path, 43)


def test_centered_maximum_across_paired_tar_differences():
    assert ev.DRAWS == 1000 and ev.DRAW_SEED == 101
    expected = [
        ("Residual", "Degree"),
        ("Pooled", "Cosine"),
        ("Residual", "Cosine"),
        ("Cosine", "A0"),
        ("Residual", "A0"),
        ("Degree", "A0"),
        ("Pooled", "A0"),
    ]
    rng = np.random.default_rng(22)
    shared = rng.uniform(-0.1, 0.1, 1001)
    results = {}
    for i, method in enumerate(ev.ARMS):
        noise = np.r_[0, rng.uniform(-0.05, 0.05, 1000)]
        results[method] = ({}, {"tar": 0.4 + i * 0.1 + shared + noise, "eer": 0.5 + shared})
    metrics, rows, radius = ev.summaries(results, {})
    assert len(metrics) == 5
    deltas = [results[m][1]["tar"] - results[c][1]["tar"] for m, c in expected]
    maxima = [max(abs(d[i] - d[0]) for d in deltas) for i in range(1, 1001)]
    assert radius == pytest.approx(sorted(maxima)[950])
    tar_rows = [row for row in rows if row["metric"] == "tar"]
    assert [(r["method"], r["control"]) for r in tar_rows] == expected
    for row, delta in zip(tar_rows, deltas, strict=True):
        assert row["delta"] == pytest.approx(delta[0])
        assert row["simultaneous95_low"] == pytest.approx(delta[0] - radius)
        assert row["simultaneous95_high"] == pytest.approx(delta[0] + radius)
        limits = np.percentile(delta[1:], [2.5, 97.5])
        assert [row["ci95_low"], row["ci95_high"]] == pytest.approx(limits)
    for row in rows:
        if row["metric"] == "eer":
            assert row["ci95_low"] == row["ci95_high"] == 0
            assert row["simultaneous95_low"] is row["simultaneous95_high"] is None


def test_reject_overlap_or_interleaved_rows(monkeypatch):
    ids = np.repeat(np.arange(500), 10)
    data = {"val": SimpleNamespace(labels=ids), "test": SimpleNamespace(labels=ids + 499)}
    monkeypatch.setattr(ev, "fresh_splits", lambda _: data)
    with pytest.raises(ValueError, match="Overlapping IDs"):
        ev.load_panel("prior")
    data["test"].labels = np.tile(np.arange(500, 1000), 10)
    with pytest.raises(ValueError, match="consecutive views"):
        ev.load_panel("prior")


@pytest.mark.parametrize("panel", ["prior", "confirm"])
def test_single_panel_end_to_end(study, monkeypatch, tmp_path, panel):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ev, "DRAWS", 20)
    monkeypatch.setitem(ev.PANEL_SIZES, panel, 16)
    generator = torch.Generator().manual_seed(5)
    data = {}
    for split, offset in (("val", 0), ("test", 16)):
        labels = torch.arange(16).repeat_interleave(10)
        x = torch.randn(160, 16, generator=generator)
        x += torch.randn(16, 16, generator=generator)[labels]
        data[split] = SimpleNamespace(
            labels=(labels + offset).tolist(),
            z=x,
            paths=[Path(str(b * 18)) for b in [0, 0, 0, 1, 1, 1, 2, 2, 3, 3] * 16],
            fingerprint=f"fake-{split}",
        )
    loaded = []

    def load(path):
        loaded.append(path)
        return data

    def forbidden(path):
        pytest.fail(f"Unexpected panel {path}")

    monkeypatch.setattr(ev, "fresh_splits", load if panel == "prior" else forbidden)
    monkeypatch.setattr(
        prepare_confirm, "confirm_splits", load if panel == "confirm" else forbidden
    )
    monkeypatch.setattr(ev, "inference_model", lambda _: torch.nn.Identity())
    monkeypatch.setattr(ev, "extract", lambda _, ds, *args: (ds.z, torch.tensor(ds.labels)))
    out = tmp_path / "out"
    ev.score(study, 43, panel, "cpu", out)
    expected = "data/face-long-eval-v1" if panel == "prior" else "data/face-confirm-v1"
    assert loaded == [Path(expected)]
    assert {p.name for p in out.iterdir()} == {"metrics.csv", "contrasts.csv", "metadata.json"}
    meta = ev.read(out / "metadata.json")
    assert meta["panel"] == panel and meta["epoch"] == 77
    assert meta["simultaneous95_half_width"] == 0
    assert set(meta["checkpoint_sha256"]) == set(ev.ARMS)
    assert "old-data-directory" not in json.dumps(meta)
    with (out / "metrics.csv").open() as src:
        metrics = list(csv.DictReader(src))
    ref = verify(*[(d.z, torch.tensor(d.labels)) for d in data.values()], fars=[0.001])
    point = ref["operating_points"][0]
    assert len(metrics) == 5
    for row in metrics:
        for key in ("tar", "far", "true_accepts", "false_accepts"):
            assert float(row[key]) == pytest.approx(point["test"][key])
        assert float(row["eer"]) == pytest.approx(ref["test"]["eer"])
        assert float(row["threshold"]) == pytest.approx(point["threshold"])
        assert int(row["within_genuine"]) == 16 * 8
        assert int(row["across_genuine"]) == 16 * 37
        assert 0 <= float(row["equal_budget_tar"]) <= 1
    with (out / "contrasts.csv").open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 35
    assert all(float(r[k]) == 0 for r in rows for k in ("delta", "ci95_low", "ci95_high"))
    with pytest.raises(FileExistsError):
        ev.score(study, 43, panel, "cpu", out)
    assert len(loaded) == 1
