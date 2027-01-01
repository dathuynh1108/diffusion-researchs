"""Train-only CLI checks using toy images with asymmetric pixel codes."""

import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from face.artifacts import save_snapshot
from face.data import _Folder
from face.studies import image_fit_data as fit
from face.studies import image_train

OFFSETS = (0, 2, 3, 5, 9, 10, 12, 17)


class PixelCode(torch.nn.Module):
    def forward(self, images):
        codes = ((images[:, :2, 0, 0] + 1) * 127.5).round().long()
        return torch.nn.functional.one_hot(codes[:, 0] + 72 * codes[:, 1], 512).float()


def publish(root, state, arm="A0"):
    folder = root / "seed-42"
    path = folder / arm / "final.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_snapshot(path, state)
    done = dict.fromkeys(image_train.ARMS, "0" * 64)
    done[arm] = image_train.sha(path)
    (folder / "done.json").write_text(json.dumps(done))


@pytest.fixture
def run_state(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "inference_model", lambda state: PixelCode())
    state = {
        "format": "face-v1",
        "config": image_train.recipe(tmp_path / "another-host", "A0", 42),
        "epoch": 77,
        "gpu": "Toy GPU",
        "cuda": "12.1",
        "precision": "bf16",
        "history": [{"epoch": i + 1, "updates": 150} for i in range(77)],
        "prefix": "a" * 64,
        "fingerprints": {k: fit.PILOT_FINGERPRINTS[k] for k in ("train", "val")},
    }
    return tmp_path / "runs", tmp_path / "data", tmp_path / "fit", state


@pytest.fixture
def toy(run_state, monkeypatch):
    root, data, out, state = run_state
    owners = ("1", "10", "2", "3", "4")
    monkeypatch.setattr(fit, "OWNERS", len(owners))
    slots = [18 * block + offset for offset in OFFSETS for block in range(4)]
    for i, name in enumerate(owners):
        folder = data / "train" / name
        folder.mkdir(parents=True)
        for slot in slots:
            image = Image.new("RGB", (112, 112))
            image.putpixel((0, 0), (slot, i, 0))
            image.save(folder / f"{slot}.png")
    train = _Folder(data / "train", 0, True, False, set(), set())
    monkeypatch.setitem(fit.PILOT_FINGERPRINTS, "train", train.fingerprint)
    state["fingerprints"]["train"] = train.fingerprint
    publish(root, state)
    return root, data, out, train, np.arange(len(owners))[:, None] * 72 + slots


@pytest.mark.parametrize("arm", ["A0", "A5v2"])
def test_cli_unflipped_numeric_blocks_and_tail(toy, run_state, monkeypatch, arm):
    root, data, out, _, expected = toy
    args = ["image_fit_data", "--seed", "42", "--device", "cpu"]
    if arm == "A5v2":
        state = run_state[-1]
        state["config"] = image_train.recipe(root, arm, 42)
        publish(root, state, arm)
        args.extend(["--arm", arm])
    for name, path in (("root", root), ("data", data), ("out", out)):
        args.extend(["--" + name, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    fit.main()
    dest = out / "seed-42.npy"
    assert list(out.iterdir()) == [dest]
    z = np.load(dest, allow_pickle=False)
    assert z.shape == (5, 32, 512) and z.dtype == np.float32
    np.testing.assert_array_equal(z, np.eye(512, dtype=np.float32)[expected])
    with pytest.raises(FileExistsError):
        fit.run(root, data, out, 42, torch.device("cpu"))


@pytest.mark.parametrize(
    "defect", ["digest", "recipe", "history", "fingerprints", "prefix"]
)
def test_checkpoint_errors_before_data_access(run_state, defect):
    root, data, out, state = run_state
    if defect == "recipe":
        state["config"]["experiment"] = "Move"
    elif defect == "history":
        state["history"][-1]["updates"] = 149
    elif defect == "fingerprints":
        state["fingerprints"]["val"] = "b" * 64
    elif defect == "prefix":
        state["prefix"] = ""
    publish(root, state)
    if defect == "digest":
        (root / "seed-42/A0/final.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        fit.run(root, data, out, 42, torch.device("cpu"))
    assert not out.exists()


def test_a5_rejects_a0_recipe_even_with_matching_digest(run_state):
    root, data, out, state = run_state
    publish(root, state, "A5v2")
    with pytest.raises(ValueError, match="A5v2 training recipe"):
        fit.run(root, data, out, 42, torch.device("cpu"), "A5v2")
    assert not out.exists()


def test_order_rejects_imbalance_duplicate_and_incomplete_identity(toy):
    _, _, _, train, _ = toy
    for stem in ("19", "2"):
        train.paths[0] = train.paths[0].with_stem(stem)
        with pytest.raises(ValueError, match="eight"):
            fit._rows(train)
    train.labels[0] = 1
    with pytest.raises(ValueError, match="32 images"):
        fit._rows(train)


def test_pixel_drift_and_invalid_output_do_not_publish(toy, monkeypatch):
    root, data, out, train, _ = toy
    monkeypatch.setattr(PixelCode, "forward", lambda self, x: torch.zeros(len(x), 512))
    with pytest.raises(ValueError, match="unit"):
        fit.run(root, data, out, 42, torch.device("cpu"))
    train.paths[0].unlink()
    with pytest.raises(ValueError, match="fingerprint"):
        fit.run(root, data, out, 42, torch.device("cpu"))
    assert not out.exists()
