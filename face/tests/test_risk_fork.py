"""Run the epoch-30 extraction CLI on generated pixels and CPU only."""

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from face.data import _Synthetic
from face.studies import risk_fork as fork


class Tiny(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.register_buffer("scale", torch.tensor(seed / 42.0))

    def forward(self, x):
        assert x.dtype == torch.float32 and x.storage_offset() == 0
        z = x[:, 0, :16, :32].reshape(-1, 512).clone()
        z[:, :256] *= self.scale
        return torch.nn.functional.normalize(z)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    root, panels, out = tmp_path / "run", tmp_path / "data", tmp_path / "out"
    loaded, checked, layouts = [], [], {}
    for i, name in enumerate(("main", "five", "reserve")):
        directory = panels / ("face-return-eval" if not i else "face-" + name)
        directory.mkdir(parents=True)
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"name": name}))
        for seed in range(42, 46):
            dest = root / name / f"seed-{seed}"
            dest.mkdir(parents=True)
            record = {"protocol": name, "panel_sha256": fork.image_train.sha(manifest)}
            (dest / "provenance.json").write_text(json.dumps(record))

        def load(path, expected=directory, number=i):
            assert path == expected
            loaded.append(path)
            # Both ends of the second, partial batch are checked by the CPU audit.
            return {
                k: _Synthetic(2 * number + j, 26 * j, 26, 5, 82, False)
                for j, k in enumerate(("val", "test"))
            }

        layouts[name] = SimpleNamespace(load_panel=load, PER_SPLIT=26, VIEWS=5)

    def verify(path, seed):
        assert path == root / "on" / f"seed-{seed}"
        checked.append(seed)
        return {"epoch": 30, "seed": seed}

    monkeypatch.setattr(fork, "PANELS", layouts)
    monkeypatch.setattr(fork.image_on, "_fork", verify)
    monkeypatch.setattr(fork, "inference_model", lambda state: Tiny(state["seed"]))
    return root, panels, out, loaded, checked


def test_cli_order_shapes_and_audit(toy, monkeypatch):
    root, panels, out, loaded, checked = toy
    argv = ["risk_fork", "--device", "cpu"]
    for option, path in (("root", root), ("panels", panels), ("out", out)):
        argv.extend(["--" + option, str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    threads = torch.get_num_threads()
    try:
        fork.main()
    finally:
        torch.set_num_threads(threads)
    assert len(set(loaded)) == len(loaded) == 3
    assert checked == [42, 43, 44, 45]
    with (out / "audit.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    for row in rows:
        name, seed = row["panel"], int(row["seed"])
        assert int(row["images"]) == 260 and int(row["checked"]) == 8
        assert float(row["max_l2"]) < 1e-3 and float(row["max_cosine_abs"]) < 1e-3
        i = list(fork.PANELS).index(name)
        with np.load(out / name / f"seed-{seed}.npz", allow_pickle=False) as arrays:
            assert arrays.files == ["val", "test"]
            for j, key in enumerate(arrays.files):
                z = arrays[key]
                assert z.shape == (26, 5, 512) and z.dtype == np.float32
                np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6)
                data = _Synthetic(2 * i + j, 26 * j, 26, 5, 82, False)
                indices = [0, 57, 127, 128, 129]
                expected = Tiny(seed)(torch.stack([data[k][0] for k in indices]))
                np.testing.assert_allclose(
                    z.reshape(130, 512)[indices], expected, atol=1e-6
                )
    with pytest.raises(FileExistsError):
        fork.run(root, panels, out, "cpu")


def test_bad_manifest_precedes_loading(toy):
    root, panels, out, loaded, checked = toy
    (panels / "face-reserve/manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        fork.run(root, panels, out, "cpu")
    assert not loaded and not checked and not out.exists()


@pytest.mark.parametrize("index", [0, -1])
def test_cpu_replay_rejects_wrong_slice(toy, monkeypatch, index):
    root, panels, out, _, _ = toy
    original = fork.image_extract._vectors

    def swapped(*args):
        vectors = original(*args)
        vectors.reshape(-1, 512)[index] = vectors[1, 1]
        return vectors

    monkeypatch.setattr(fork.image_extract, "_vectors", swapped)
    with pytest.raises(ValueError, match="tolerance"):
        fork.run(root, panels, out, "cpu")
    assert not out.exists() and not list(out.parent.glob(".risk-fork-*"))
