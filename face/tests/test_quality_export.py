"""Replay exports with a tiny CPU backbone and synthetic validation images."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from face import artifacts, models
from face.studies import quality_export as export


@pytest.fixture
def sample(tmp_path, monkeypatch):
    original, work, out = (tmp_path / key for key in ("original", "quality", "export"))
    checkpoint = original / "results/seed-42/A0/final.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"test checkpoint")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        encoder = artifacts.Embedding(models.build_encoder({"backbone": "tiny"})).eval()

    def load(folder, seed, name):
        assert (folder, seed, name) == (checkpoint.parent.parent, 42, "A0")
        return encoder

    monkeypatch.setattr(export.image_fit_data, "_encoder", load)
    monkeypatch.setattr(export.five, "PER_SPLIT", 8)
    owners = list(range(10, 18))
    monkeypatch.setattr(export.quality_fresh, "_subjects", lambda: {"val": owners})
    monkeypatch.setattr(export.quality_fresh, "_manifest", lambda: {"sample": True})
    panel = work / "fresh-images"
    rng = np.random.default_rng(43)
    for owner in owners:
        folder = panel / "val" / str(owner)
        folder.mkdir(parents=True)
        for i in range(5):
            rgb = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(folder / f"{i}.png")
    dataset, record = export.five._split(
        panel, "val", owners, set(), set(), cache=False
    )
    artifacts.write_json(
        panel / "manifest.json", {"sample": True, "splits": {"val": record}}
    )
    x = torch.stack([dataset[i][0] for i in range(40)])
    with torch.inference_mode():
        z = encoder(x).numpy().reshape(8, 5, 512)
    cache = work / "fresh/seed-42.npz"
    cache.parent.mkdir()
    # The object-valued member must never be loaded.
    np.savez(cache, val=z, test=np.array([None]))
    (cache.parent / "audit.csv").write_text(
        "seed,checkpoint,vectors\n"
        f"42,{export.image_train.sha(checkpoint)},{export.image_train.sha(cache)}\n",
        encoding="utf-8",
    )
    path = work / "models/seed-42/both.npz"
    path.parent.mkdir(parents=True)
    head = export.CompactHead(
        np.eye(512) + 0.01 * rng.normal(size=(512, 512)), rng.normal(size=512) * 0.01
    )
    head.save(path)
    (work / "models/heads.csv").write_text(
        f"seed,method,sha256\n42,both,{export.image_train.sha(path)}\n",
        encoding="utf-8",
    )
    return original, work, out, x, head.encode(z.reshape(40, 512))


def test_complete_cpu_package_and_no_overwrite(sample):
    original, work, out, x, expected = sample
    audit = export.run(original, work, out)
    assert {p.name for p in out.iterdir()} == {"audit.json", export.MODEL}
    assert audit == json.loads((out / "audit.json").read_text())
    assert audit["seed"] == 42 and audit["dimension"] == 512
    assert audit["images"] == 16 and audit["pairs"] == 120
    assert audit["model_sha256"] == export.image_train.sha(out / export.MODEL)
    loaded = torch.jit.load(str(out / export.MODEL), map_location="cpu").eval()
    with torch.inference_mode():
        np.testing.assert_allclose(loaded(x).numpy(), expected, rtol=0, atol=1e-6)
    with pytest.raises(FileExistsError):
        export.run(original, work, out)


@pytest.mark.parametrize("failure", ["cache", "mismatch", "width", "rank", "head"])
def test_invalid_input_never_publishes_export(sample, failure):
    original, work, out, _, _ = sample
    cache = work / "fresh/seed-42.npz"
    if failure == "head":
        (work / "models/heads.csv").write_text("seed,method,sha256\n42,both,stale\n")
        reason = "head digest"
    elif failure in ("width", "rank"):
        matrix = np.eye(512, 128 if failure == "width" else 512, dtype=np.float32)
        matrix[-1] = 0
        np.savez(
            work / "models/seed-42/both.npz",
            matrix=matrix,
            offset=np.zeros(512, dtype=np.float32),
        )
        reason = "512-dimensional" if failure == "width" else "full-rank"
    else:
        previous = export.image_train.sha(cache)
        with np.load(cache, allow_pickle=False) as data:
            inverted = -data["val"]
        np.savez(cache, val=inverted)
        reason = "checkpoint"
        if failure == "mismatch":
            path = cache.parent / "audit.csv"
            path.write_text(
                path.read_text().replace(previous, export.image_train.sha(cache))
            )
            reason = "reference vectors"
    with pytest.raises(ValueError, match=reason):
        export.run(original, work, out)
    assert not out.exists() and not list(out.parent.glob(".quality-export-*"))
