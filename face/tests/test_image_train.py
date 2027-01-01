from pathlib import Path

import pytest
import torch

from face.artifacts import inference_model, load_snapshot
from face.data import PKBatchSampler, build_data
from face.studies import image_train as job


def test_all_image_arms_and_exact_resume(tmp_path):
    def recipe(name):
        cfg = job.recipe(Path("toy"), name, 42)
        cfg["model"].update(backbone="tiny", dimension=16)
        cfg["train"].update(epochs=6, p=3, k=4, batches_per_epoch=2)
        return cfg

    device = torch.device("cpu")
    ds = build_data(
        {"kind": "synthetic", "train_ids": 6, "val_ids": 5, "images_per_id": 4}, 4
    )
    sampler = PKBatchSampler(ds["train"].labels, 3, 4, 2, 42)
    train, val = (job.Resident(ds[key], device) for key in ("train", "val"))
    fingerprints = {key: d.fingerprint for key, d in ds.items()}
    fixed = train, val, sampler, fingerprints
    prefix = tmp_path / "prefix" / "final.pt"
    job.stage(prefix.parent, recipe("A0"), *fixed)
    state = load_snapshot(prefix)
    assert state["epoch"] == 2 and not state["history"][1]["aux"]
    assert state["optimizer"]["state"] and state["scheduler"]["last_epoch"] == 2
    for arm in job.ARMS:
        folder = tmp_path / arm
        job.stage(folder, recipe(arm), *fixed, prefix=prefix)
        done = load_snapshot(folder / "final.pt")
        assert done["history"][:2] == state["history"] and done["epoch"] == 6
        assert done["prefix"] == job.sha(prefix)
        assert (done["history"][-1]["aux"] > 0) == (arm != "A0")
        assert "head" not in done and "optimizer" not in done
        assert not torch.equal(
            done["encoder"]["0.weight"], state["encoder"]["0.weight"]
        )
        net = inference_model(done)
        images, _ = next(val.ordered(5))
        with torch.no_grad():
            torch.testing.assert_close(net(images)[0], net(images[:1])[0])
        assert load_snapshot(folder / "resume.pt")["epoch"] == 5
    folder = tmp_path / "Move"
    (folder / "final.pt").rename(tmp_path / "first.pt")
    job.stage(folder, recipe("Move"), *fixed, prefix=prefix)
    first = load_snapshot(tmp_path / "first.pt")
    second = load_snapshot(folder / "final.pt")
    assert all(
        torch.equal(w, second["encoder"][key]) for key, w in first["encoder"].items()
    )
    with pytest.raises(ValueError, match="Incompatible"):
        job.stage(folder, recipe("Cut"), *fixed, prefix=prefix)
    with pytest.raises(ValueError, match="Incompatible"):
        job.stage(folder, recipe("Move"), train, val, sampler, {}, prefix=prefix)


def test_locked_recipe(tmp_path):
    for name in job.ARMS:
        cfg = job.recipe(tmp_path, name, 42)
        assert cfg["experiment"] == name
        assert cfg["train"]["epochs"] == 77
        assert cfg["train"]["batches_per_epoch"] == 150
        assert cfg["train"]["p"] == 16 and cfg["train"]["k"] == 8
        assert job.coefficient(cfg["graph"], 2, 0, 150) == pytest.approx(
            0 if name == "A0" else 0.05 / 300
        )
        assert job.coefficient(cfg["graph"], 76, 149, 150) == (
            0 if name == "A0" else 0.05
        )
    with pytest.raises(ValueError):
        job.recipe(tmp_path, "unknown", 42)
