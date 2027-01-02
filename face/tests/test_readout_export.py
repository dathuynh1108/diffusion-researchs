"""Check TorchScript outputs and provenance with two distinct tiny spatial heads."""

import csv

import numpy as np
import pytest
import torch
from torch import nn

from face.artifacts import Embedding
from face.studies import readout_export as export


@pytest.fixture
def sample(tmp_path, monkeypatch):
    snapshot = tmp_path / "graph_full/results/seed-42/A0/final.pt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"A0 checkpoint")
    checkpoint = export.image_train.sha(snapshot)
    source = tmp_path / "quality/readout-final"
    (source / "models").mkdir(parents=True)
    reference = tmp_path / "report"
    (reference / "layers").mkdir(parents=True)
    (reference / "readout/dev").mkdir(parents=True)
    monkeypatch.setattr(export, "REPORT", reference)
    rgb = np.random.default_rng(89).integers(0, 256, (8, 112, 112, 3), dtype=np.uint8)
    monkeypatch.setattr(export.readout_fold, "_fit_crops", lambda *_: rgb)
    layers = [nn.AdaptiveAvgPool2d(1)] + [nn.Identity() for _ in range(11)]
    backbone = Embedding(
        nn.Sequential(*layers, nn.Flatten(), nn.Linear(3, 512), nn.BatchNorm1d(512))
    )

    def encoder(folder, seed, arm):
        assert (folder, seed, arm) == (snapshot.parent.parent, 42, "A0")
        return backbone

    monkeypatch.setattr(export.image_fit_data, "_encoder", encoder)
    layers_csv = "panel,seed,checkpoint\n"
    audit = "panel,seed,model_sha256\n"
    points = "source,target,seed,method,strength,cut,strict\n"
    locked = "panel,seed,split,method,strength,cut,strict\n"
    for panel, strength, cut in (("muct", 100, 0.2), ("fei", 10, 0.4)):
        path = source / f"models/{panel}-42.npz"
        weight = np.random.default_rng(strength).normal(size=(3, 512)).astype("f")
        bias = np.full(512, cut, dtype="f")
        np.savez(path, weight=weight, bias=bias, cut=cut, strict=cut + 0.1)
        layers_csv += f"{panel},42,{checkpoint}\n"
        audit += f"{panel},42,{export.image_train.sha(path)}\n"
        points += f"{panel},{panel},42,spatial,{strength},{cut},{cut + 0.1}\n"
        locked += f"{panel},42,0,spatial,{strength},{cut},{cut + 0.1}\n"
    (reference / "layers/audit.csv").write_text(layers_csv)
    (reference / "readout/dev/points.csv").write_text(locked)
    (source / "audit.csv").write_text(audit)
    (source / "points.csv").write_text(points)
    return tmp_path, source, snapshot, rgb


def test_exports_both_folded_models_and_replays_single_images(sample):
    runs, source, _, rgb = sample
    out = runs / "out"
    export.run(runs, out)
    with (out / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["panel"] for r in rows] == ["muct", "fei"]
    for record in rows:
        path = out / record["model"]
        assert export.image_train.sha(path) == record["model_sha256"]
        assert record["fit_images"] == "8"
        assert float(record["single_vs_eager_l2"]) < 1e-5
        assert float(record["batch_vs_eager_l2"]) < 1e-5
        loaded = torch.jit.load(str(path)).eval()
        x = torch.from_numpy(rgb).float().permute(0, 3, 1, 2) / 127.5 - 1
        with np.load(source / f"models/{record['panel']}-42.npz") as head:
            y = x.mean((2, 3)) @ torch.from_numpy(head["weight"]) + torch.from_numpy(
                head["bias"]
            )
        torch.testing.assert_close(loaded(x[:1]), nn.functional.normalize(y[:1]))
        torch.testing.assert_close(loaded(x), nn.functional.normalize(y))
        assert set(loaded.state_dict()) == {"encoder.13.weight", "encoder.13.bias"}
        with pytest.raises(torch.jit.Error, match="Expected RGB"):
            loaded(x[:, :, :111])
    with pytest.raises(FileExistsError):
        export.run(runs, out)


@pytest.mark.parametrize("fault", ["checkpoint", "head", "panel", "cut"])
def test_rejects_wrong_source_without_partial_export(sample, fault):
    runs, source, snapshot, _ = sample
    out = runs / "out"
    if fault == "checkpoint":
        snapshot.write_bytes(b"changed")
    elif fault == "head":
        (source / "models/fei-42.npz").write_bytes(
            (source / "models/muct-42.npz").read_bytes()
        )
    else:
        path = source / "points.csv"
        text = path.read_text()
        if fault == "panel":
            text = text.replace("fei,fei,", "fei,muct,")
        else:
            text = text.replace("spatial,10,0.4", "spatial,10,0.3")
        path.write_text(text)
    with pytest.raises(ValueError):
        export.run(runs, out)
    assert not out.exists()
