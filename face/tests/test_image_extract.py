"""Run the complete extraction CLI on synthetic pixels and tiny checkpoints."""

import json
import sys

import numpy as np
import pytest
import torch

from face.artifacts import inference_model, load_snapshot, save_snapshot
from face.data import _Synthetic
from face.models import build_encoder
from face.studies import image_extract, image_panel, image_train
from face.studies.prepare_eval import PILOT_FINGERPRINTS


@pytest.fixture
def toy(tmp_path, monkeypatch):
    root, out = tmp_path / "runs", tmp_path / "vectors"
    folder = root / "seed-42"
    panel = tmp_path / "panel"
    original = image_train.recipe

    def recipe(path, arm, seed):
        cfg = original(path, arm, seed)
        cfg["model"]["backbone"] = "tiny"
        return cfg

    monkeypatch.setattr(image_train, "recipe", recipe)
    monkeypatch.setattr(image_panel, "PER_SPLIT", 2)
    splits = {
        key: _Synthetic(i, 2 * i, 2, 10, 123, False)
        for i, key in enumerate(("val", "test"))
    }

    def load(path):
        assert path == panel
        return splits

    monkeypatch.setattr(image_panel, "load_panel", load)
    done = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10)
        for index, arm in enumerate(image_train.ARMS):
            cfg = recipe(tmp_path / "different-host", arm, 42)
            state = {
                "format": "face-v1",
                "config": cfg,
                "encoder": build_encoder(cfg["model"]).state_dict(),
                "epoch": 77,
                "gpu": "Toy GPU",
                "cuda": "12.1",
                "precision": "bf16",
                "history": [
                    {
                        "epoch": i + 1,
                        "updates": 150,
                        "seconds": 3.25 if i < 2 else 4.5 + index,
                    }
                    for i in range(77)
                ],
                "prefix": "a" * 64,
                "fingerprints": {k: PILOT_FINGERPRINTS[k] for k in ("train", "val")},
            }
            path = folder / arm / "final.pt"
            path.parent.mkdir(parents=True)
            save_snapshot(path, state)
            done[arm] = image_train.sha(path)
    (folder / "done.json").write_text(json.dumps(done))
    return root, panel, out, splits


def test_cli_outputs_ordered_head_free_vectors(toy, monkeypatch, capsys):
    root, panel, out, splits = toy
    args = ["image_extract", "--seed", "42", "--device", "cpu"]
    for name, path in (("root", root), ("panel", panel), ("out", out)):
        args.extend(["--" + name, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    image_extract.main()
    assert str(root) not in capsys.readouterr().out
    dest = out / "seed-42"
    assert set(dest.iterdir()) == {dest / f"{arm}.npz" for arm in image_train.ARMS}
    for arm in image_train.ARMS:
        model = inference_model(load_snapshot(root / "seed-42" / arm / "final.pt"))
        with np.load(dest / f"{arm}.npz", allow_pickle=False) as arrays:
            assert set(arrays.files) == {"val", "test"}
            for name, data in splits.items():
                z = arrays[name]
                assert z.shape == (2, 10, 512) and z.dtype == np.float32
                np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6)
                images = torch.stack([data[i][0] for i in range(len(data))])
                with torch.inference_mode():
                    expected = model(images).numpy().reshape(z.shape)
                np.testing.assert_allclose(z, expected, atol=1e-6)
    with pytest.raises(FileExistsError):
        image_extract.run(root, panel, out, 42, torch.device("cpu"))


@pytest.mark.parametrize(
    "defect, message",
    [
        ("missing", "five"),
        ("digest", "digest"),
        ("epoch", "77"),
        ("history", "77"),
        ("fp32", "CUDA BF16"),
        ("cpu", "CUDA BF16"),
        ("missing_gpu", "CUDA BF16"),
        ("empty_cuda", "CUDA BF16"),
        ("missing_cuda", "CUDA BF16"),
        ("index", "ordered epochs"),
        ("float_epoch", "ordered epochs"),
        ("updates", "150 updates"),
        ("missing_updates", "150 updates"),
        ("first_timing", "warmup"),
        ("second_timing", "warmup"),
        ("prefix", "prefix"),
        ("empty", "prefix"),
        ("fingerprints", "fingerprints"),
        ("arm", "recipe"),
        ("seed", "recipe"),
    ],
)
def test_bad_runs_are_rejected_before_opening_the_panel(
    toy, monkeypatch, defect, message
):
    root, panel, out, _ = toy
    folder = root / "seed-42"
    marker = folder / "done.json"
    done = json.loads(marker.read_text())
    arm = image_train.ARMS[-1]
    path = folder / arm / "final.pt"
    if defect == "missing":
        del done[arm]
    elif defect == "digest":
        done[arm] = "0" * 64
    else:
        state = load_snapshot(path)
        if defect == "epoch":
            state["epoch"] = 76
        elif defect == "history":
            state["history"].pop()
        elif defect == "fp32":
            state["precision"] = "fp32"
        elif defect == "cpu":
            state["gpu"] = " CPU "
        elif defect == "missing_gpu":
            del state["gpu"]
        elif defect == "empty_cuda":
            state["cuda"] = " "
        elif defect == "missing_cuda":
            state["cuda"] = None
        elif defect == "index":
            state["history"][17]["epoch"] = 17
        elif defect == "float_epoch":
            state["history"][17]["epoch"] = 18.0
        elif defect == "updates":
            state["history"][-1]["updates"] = 149
        elif defect == "missing_updates":
            del state["history"][3]["updates"]
        elif defect == "first_timing":
            state["history"][0]["seconds"] += 0.01
        elif defect == "second_timing":
            state["history"][1]["seconds"] += 0.01
        elif defect == "prefix":
            state["prefix"] = "b" * 64
        elif defect == "empty":
            state["prefix"] = ""
        elif defect == "fingerprints":
            state["fingerprints"]["test"] = "extra"
        elif defect == "arm":
            state["config"]["experiment"] = "A0"
        elif defect == "seed":
            state["config"]["seed"] = 43
        save_snapshot(path, state)
        done[arm] = image_train.sha(path)
    marker.write_text(json.dumps(done))
    monkeypatch.setattr(
        image_panel, "load_panel", lambda _: pytest.fail("panel opened")
    )
    with pytest.raises(ValueError, match=message):
        image_extract.run(root, panel, out, 42, torch.device("cpu"))
    assert not out.exists()


def test_invalid_final_vectors_leave_no_partial_seed(toy):
    root, panel, out, _ = toy
    folder = root / "seed-42"
    arm = image_train.ARMS[-1]
    path = folder / arm / "final.pt"
    state = load_snapshot(path)
    for value in state["encoder"].values():
        value.zero_()
    save_snapshot(path, state)
    marker = folder / "done.json"
    done = json.loads(marker.read_text())
    done[arm] = image_train.sha(path)
    marker.write_text(json.dumps(done))
    with pytest.raises(ValueError, match="unit"):
        image_extract.run(root, panel, out, 42, torch.device("cpu"))
    assert not list(out.iterdir())
