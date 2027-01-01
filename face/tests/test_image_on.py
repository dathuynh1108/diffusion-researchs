"""Exercise late activation with a small optimizer and real checkpoint writes."""

import json

import pytest
import torch

from face.artifacts import load_snapshot
from face.data import PKBatchSampler, build_data
from face.studies import image_on as on
from face.studies import image_train as train


@pytest.mark.parametrize("groups", [("all",), ("controls", "graph")])
def test_on(tmp_path, monkeypatch, groups):
    original = on.recipe
    data = tmp_path / "data"
    seed = 42

    def tiny(data, arm, seed):
        cfg = original(data, arm, seed)
        cfg["model"].update(backbone="tiny", dimension=16)
        cfg["train"].update(epochs=11, p=3, k=4, batches_per_epoch=2)
        return cfg

    monkeypatch.setattr(on, "recipe", tiny)
    monkeypatch.setattr(train, "FORK_EPOCH", 5)
    monkeypatch.setattr(on.image_extract, "_warmup", lambda *args: None)
    ds = build_data(
        {"kind": "synthetic", "train_ids": 6, "val_ids": 5, "images_per_id": 4}, 4
    )
    device = torch.device("cpu")

    def inputs(*args):
        return (
            train.Resident(ds["train"], device),
            train.Resident(ds["val"], device),
            PKBatchSampler(ds["train"].labels, 3, 4, 2, seed),
            {k: d.fingerprint for k, d in ds.items()},
        )

    monkeypatch.setattr(train, "inputs", inputs)
    base = tmp_path / "seed-42"
    for group in groups:
        on.fit(data, base, seed, device, group)
    assert max(json.loads((base / "replay.json").read_text()).values()) == 0
    assert set(on.verify(base, seed)) == set(on.ARMS)
    fork = base / "fork/resume.pt"
    state = load_snapshot(fork)
    assert state["epoch"] == state["scheduler"]["last_epoch"] == 5
    for arm in on.ARMS:
        snapshot = load_snapshot(base / arm / "final.pt")
        assert snapshot["history"][:5] == state["history"]
        assert all((r["aux"] > 0) == (arm != "A0") for r in snapshot["history"][5:])
    with pytest.raises(ValueError, match="Invalid epoch-30 parent"):
        train.stage(
            tmp_path / "bad",
            tiny(data, "U", seed),
            *inputs(),
            prefix=fork,
            fork_parent="U",
        )
    with pytest.raises(ValueError, match="Invalid warmup"):
        train.stage(
            tmp_path / "bad",
            tiny(data, "U", seed),
            *inputs(),
            prefix=fork,
            fork_parent="A5v2",
        )
    with pytest.raises(ValueError, match="Invalid ArcFace"):
        on.verify(base, 43)
    (base / "A3/history.json").write_text("{}")
    with pytest.raises(ValueError, match="history"):
        on.verify(base, seed)


def test_activation_strength(tmp_path):
    for arm in on.ARMS:
        cfg = on.recipe(tmp_path, arm, 42)
        assert train.coefficient(cfg["graph"], 30, 0, 150) == (
            0 if arm == "A0" else 0.05
        )
        assert cfg["train"]["epochs"] == 77
    with pytest.raises(ValueError):
        on.recipe(tmp_path, "Cut", 42)


@pytest.mark.parametrize("protocol", ["main", "five", "reserve"])
def test_extraction_binds_models_and_panel(tmp_path, monkeypatch, protocol):
    from face.studies import image_on_extract as extract

    folder = tmp_path / "run/seed-42"
    for arm in on.ARMS:
        (folder / arm).mkdir(parents=True)
        (folder / arm / "final.pt").write_text(arm)
    panel = tmp_path / "panel"
    panel.mkdir()
    (panel / "manifest.json").write_text(protocol)
    monkeypatch.setattr(on, "verify", lambda base, seed: dict.fromkeys(on.ARMS))

    def publish(models, p, out, seed, device, layout):
        assert layout is extract.PANELS[protocol]
        assert seed == 42 and p == panel
        (out / folder.name).mkdir(parents=True)
        while models:
            arm, _ = models.popitem()
            (out / folder.name / f"{arm}.npz").write_text(arm + protocol)

    monkeypatch.setattr(extract.image_extract, "publish", publish)
    out = tmp_path / "output"
    extract.run(folder.parent, panel, protocol, out, 42, torch.device("cpu"))
    record = json.loads((out / folder.name / "provenance.json").read_text())
    assert record["protocol"] == protocol and set(record["models"]) == set(on.ARMS)
    assert record["panel_sha256"] == train.sha(panel / "manifest.json")
    for name in on.ARMS:
        assert record["models"][name] == train.sha(folder / name / "final.pt")
        assert record["embeddings"][name] == train.sha(
            out / folder.name / f"{name}.npz"
        )
