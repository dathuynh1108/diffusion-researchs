"""Fork a tiny network and exercise the switch, replay and integrity checks."""

import json

import pytest
import torch

from face.artifacts import load_snapshot, write_json
from face.data import PKBatchSampler, build_data
from face.studies import image_late as late
from face.studies import image_train as train


def test_late_switch_and_replay(tmp_path, monkeypatch):
    seed, device = 42, torch.device("cpu")
    original = train.recipe
    original_trial = late.trial

    def tiny(cfg):
        cfg["model"].update(backbone="tiny", dimension=16)
        cfg["train"].update(epochs=11, p=3, k=4, batches_per_epoch=2)
        return cfg

    def recipe(root, arm, seed):
        return tiny(original(root, arm, seed))

    monkeypatch.setattr(train, "recipe", recipe)
    monkeypatch.setattr(late, "trial", lambda *args: tiny(original_trial(*args)))
    monkeypatch.setattr(train, "FORK_EPOCH", 5)
    # Only the production extractor needs a CUDA/77 epoch history.
    monkeypatch.setattr(late.image_extract, "_warmup", lambda *args: None)
    ds = build_data(
        {"kind": "synthetic", "train_ids": 6, "val_ids": 5, "images_per_id": 4}, 4
    )
    sampler = PKBatchSampler(ds["train"].labels, 3, 4, 2, seed)
    t, v = (train.Resident(ds[key], device) for key in ("train", "val"))
    fingerprints = {key: d.fingerprint for key, d in ds.items()}
    monkeypatch.setattr(train, "inputs", lambda *args: (t, v, sampler, fingerprints))

    root, output, late_root = (tmp_path / x for x in ("data", "results", "late"))
    train.run(root, output, seed, device, late_root)
    primary = output / "seed-42"
    base = late_root / "seed-42"
    assert load_snapshot(primary / "A5v2/resume.pt")["epoch"] == 10
    fork = base / "fork/resume.pt"
    assert load_snapshot(fork)["epoch"] == 5
    late.fit(root, primary, base, seed, device)
    errors = json.loads((base / "replay.json").read_text())
    assert max(errors.values()) == 0
    assert set(late.verify(primary, base, seed)) == {"A3", "A0"}
    a3 = load_snapshot(base / "A3/final.pt")
    a0 = load_snapshot(base / "A0/final.pt")
    assert a3["prefix"] == a0["prefix"] == train.sha(fork)
    assert a3["history"][:5] == a0["history"][:5] == load_snapshot(fork)["history"]
    assert all(row["aux"] == 0 for row in a0["history"][5:])
    assert all(row["aux"] > 0 for row in a3["history"][5:])
    assert not torch.equal(a3["encoder"]["0.weight"], a0["encoder"]["0.weight"])
    with pytest.raises(ValueError, match="Invalid warmup"):
        train.stage(
            tmp_path / "bad",
            recipe(root, "A0", seed),
            t,
            v,
            sampler,
            fingerprints,
            prefix=fork,
        )

    write_json(base / "A3/history.json", {})
    with pytest.raises(ValueError, match="history"):
        late.verify(primary, base, seed)


def test_switch_is_exact_mass_term(tmp_path):
    x = torch.randn(16, 12, requires_grad=True)
    y = torch.arange(4).repeat_interleave(4)
    cfg = late.trial(late.config(tmp_path), "A3", 42)
    mass = train.penalty(x, y, cfg)
    total, details = train.auxiliary(x, y, train.recipe(tmp_path, "A5v2", 42)["graph"])
    extra = 2.5 * sum(details[f"t{i}/conditional_kl"] for i in range(1, 5))
    torch.testing.assert_close(mass, total - extra)
    assert train.coefficient(cfg["graph"], 30, 0, 150) == 0.05
