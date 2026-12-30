import pytest

from face.long_study import METHODS, SEEDS, claim, config, trial


def test_long_schedule_and_controls(tmp_path):
    cfg = config(tmp_path)
    base = trial(cfg, "A0", 42)
    mass = trial(cfg, "A3", 42)
    variant = trial(cfg, "A5v2", 42)
    assert base["train"] == mass["train"] == variant["train"]
    assert base["train"]["epochs"] * base["train"]["batches_per_epoch"] == 11_550
    assert variant["graph"] == dict(mass["graph"], mode="align", conditional_multiplier=10.0)
    assert trial(cfg, "A6", 42)["graph"]["gamma"] == 0.02
    assert trial(cfg, "A7", 42)["graph"]["steps"] == [2, 3, 4]
    with pytest.raises(ValueError):
        trial(cfg, "A1", 42)


def test_claim_once_after_ready(tmp_path):
    assert claim(tmp_path, 0) is None
    for seed in SEEDS:
        folder = tmp_path / "warmup" / f"seed-{seed}"
        folder.mkdir(parents=True)
        (folder / "ready.json").touch()
        assert [claim(tmp_path, k) for k in range(5)] == [(m, seed) for m in METHODS]
        assert claim(tmp_path, 6) is None
