"""Replay synthetic checkpoints without accessing any image folders."""

import csv
import json
import sys

import numpy as np
import pytest
import torch

from face import artifacts
from face.data import _Synthetic
from face.models import build_encoder
from face.studies import image_export, image_panel, image_train
from face.studies.prepare_eval import PILOT_FINGERPRINTS


@pytest.fixture
def toy(tmp_path, monkeypatch):
    root, panel, vectors, out = (
        tmp_path / x for x in ("runs", "panel", "vectors", "out")
    )
    original = image_train.recipe

    def recipe(path, arm, seed):
        cfg = original(path, arm, seed)
        cfg["model"]["backbone"] = "tiny"
        return cfg

    monkeypatch.setattr(image_train, "recipe", recipe)
    monkeypatch.setattr(image_panel, "PER_SPLIT", 2)
    splits = {
        key: _Synthetic(i, 2 * i, 2, 10, 53, False)
        for i, key in enumerate(("val", "test"))
    }
    monkeypatch.setattr(image_panel, "load_panel", lambda path: splits)
    images = {
        key: torch.stack([ds[i][0] for i in range(len(ds))])
        for key, ds in splits.items()
    }

    def create(seeds):
        monkeypatch.setattr(image_train, "SEEDS", seeds)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            for seed in seeds:
                folder = root / f"seed-{seed}"
                arrays = vectors / folder.name
                arrays.mkdir(parents=True)
                done = {}
                prefix = None
                for arm in ("prefix", *image_train.ARMS):
                    warmup = arm == "prefix"
                    epochs = 2 if warmup else 77
                    cfg = recipe(tmp_path / "training", "A0" if warmup else arm, seed)
                    record = {
                        "format": "face-v1",
                        "config": cfg,
                        "gpu": "Toy",
                        "cuda": "12",
                        "torch": "toy",
                        "precision": "bf16",
                        "fingerprints": {
                            k: PILOT_FINGERPRINTS[k] for k in ("train", "val")
                        },
                        "prefix": prefix,
                        "history": [
                            {"epoch": i + 1, "updates": 150, "seconds": 1.0}
                            for i in range(epochs)
                        ],
                    }
                    path = folder / arm / "final.pt"
                    path.parent.mkdir(parents=True)
                    artifacts.write_json(path.parent / "history.json", record)
                    state = dict(
                        record,
                        epoch=epochs,
                        encoder=build_encoder(cfg["model"]).state_dict(),
                    )
                    artifacts.save_snapshot(path, state)
                    if warmup:
                        prefix = image_train.sha(path)
                        continue
                    done[arm] = image_train.sha(path)
                    model = artifacts.inference_model(state)
                    with torch.inference_mode():
                        np.savez(
                            arrays / f"{arm}.npz",
                            **{
                                k: model(x).numpy().reshape(2, 10, 512)
                                for k, x in images.items()
                            },
                        )
                artifacts.write_json(folder / "done.json", done)
        return root, panel, vectors, out

    return create


def test_offline_export_and_replay(toy, monkeypatch):
    root, panel, vectors, out = toy(image_train.SEEDS)
    args = ["image_export"]
    for key, path in (
        ("root", root),
        ("panel", panel),
        ("embeddings", vectors),
        ("out", out),
    ):
        args.extend(["--" + key, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    image_export.main()
    assert {p.name for p in out.iterdir()} == {"audit.csv", "seed-42"}
    scripts = out / "seed-42"
    assert {p.name for p in scripts.iterdir()} == {
        f"{arm}.pt" for arm in image_train.ARMS
    }
    text = (out / "audit.csv").read_text()
    assert str(root.parent) not in text
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == 20
    assert {(int(r["seed"]), r["arm"]) for r in rows} == {
        (seed, arm) for seed in image_train.SEEDS for arm in image_train.ARMS
    }
    for row in rows:
        assert row["images"] == "8" and row["pairs"] == "12"
        for key in ("max_abs", "max_l2", "max_cosine_abs"):
            assert float(row[key]) < 1e-5
            if row["seed"] == "42":
                assert float(row["script_" + key]) < 1e-5
            else:
                assert not row["script_" + key]
    with pytest.raises(FileExistsError):
        image_export.run(root, panel, vectors, out)


@pytest.mark.parametrize("arm", ["prefix", "A5v2"])
def test_saved_json_must_match_checkpoint(toy, arm):
    root, panel, vectors, out = toy((42,))
    path = root / "seed-42" / arm / "history.json"
    record = json.loads(path.read_text())
    record["history"][-1]["seconds"] += 0.1
    artifacts.write_json(path, record)
    with pytest.raises(ValueError, match="history"):
        image_export.run(root, panel, vectors, out)
    assert not out.exists()


def test_replacing_warmup_changes_digest(toy):
    root, panel, vectors, out = toy((42,))
    path = root / "seed-42" / "prefix" / "final.pt"
    state = artifacts.load_snapshot(path)
    state["encoder"]["0.weight"].zero_()
    artifacts.save_snapshot(path, state)
    with pytest.raises(ValueError, match="digest"):
        image_export.run(root, panel, vectors, out)
    assert not out.exists()


def test_changed_test_vectors_leave_no_partial_exports(toy):
    root, panel, vectors, out = toy((42,))
    path = vectors / "seed-42" / "A5v2.npz"
    with np.load(path, allow_pickle=False) as data:
        val, test = data["val"], data["test"]
    test[1, 1] *= -1
    np.savez(path, val=val, test=test)
    with pytest.raises(ValueError, match="tolerance"):
        image_export.run(root, panel, vectors, out)
    assert not out.exists()


def test_pair_cosines_and_tighter_script_tolerance():
    a = np.zeros((2, 4, 512), dtype=np.float32)
    a[:, :, 0] = 1
    a[:, 1, :2] = [0, 1]
    b = a.copy()
    b[0, 0, 1] = 0.0003
    e = image_export._compare(a, b)
    assert e["max_cosine_abs"] == pytest.approx(0.0003)
    with pytest.raises(ValueError, match="tolerance"):
        image_export._compare(a, b, scripted=True)
