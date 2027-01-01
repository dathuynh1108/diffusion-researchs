"""Match optimizer tensors and preserve non-resource fields when comparing runs."""

import torch

from face.studies import image_on_audit as audit


def test_nested_states_and_history():
    tensor = torch.tensor([1.0, 2.0])
    a = {"state": {1: {"buffer": tensor}}, "schedule": [1, (2, 3)]}
    b = {"state": {1: {"buffer": tensor.clone()}}, "schedule": [1, (2, 3)]}
    assert audit._equal(a, b)
    b["state"][1]["buffer"][1] = 3
    assert not audit._equal(a, b)
    assert not audit._equal(tensor, tensor.double())
    assert not audit._equal((1,), [1])
    assert not audit._equal(a, {})

    raw = {
        "epoch": 31,
        "loss": 1.0,
        "seconds": 1.3,
        "images_sec": 200.0,
        "peak_bytes": 23,
        "dev": {"tar": 0.5},
    }
    assert audit._portable([raw]) == [{"epoch": 31, "loss": 1.0, "dev": {"tar": 0.5}}]
    assert "seconds" in raw


def test_count_shared_training_once(monkeypatch, tmp_path):
    monkeypatch.setattr(
        audit.image_curves, "_history", lambda *args: ("hash", range(77))
    )
    monkeypatch.setattr(
        audit.image_curves,
        "_epoch",
        lambda row, seed, arm, epoch: {"arm": arm, "epoch": epoch, "shared_prefix": -1},
    )
    rows = list(audit._training(tmp_path, 42))
    assert len(rows) == 30 + 4 * 47
    assert sum(r["shared_prefix"] for r in rows) == 30
    assert {r["arm"] for r in rows if r["epoch"] == 30} == {"A0"}
    assert {r["arm"] for r in rows if r["epoch"] == 31} == set(audit.image_on.ARMS)
