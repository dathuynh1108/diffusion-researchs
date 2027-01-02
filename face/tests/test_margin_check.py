import numpy as np
import pytest

from face.studies import margin_check as mc


def test_locked_contrast_uses_paired_draws_and_effect_sign():
    noise = np.random.default_rng(102).uniform(0.7, 0.8, (4, 1001))
    scores = {m: noise.copy() for m in mc.METHODS}
    scores["fixed"] -= np.array([0.04, 0.02, -0.04, 0.02])[:, None]
    effects = {r["method"]: r for r in mc.effects(scores)}
    row = effects["fixed"]
    assert row["log_tar"] == pytest.approx(noise[:, 0].mean() - 0.01)
    assert row["delta"] == pytest.approx(0.01)
    assert row["wins_reverse"] == 3
    assert row["lo"] == pytest.approx(0.01)
    assert row["hi"] == pytest.approx(0.01)
    assert len(effects) == 13
    assert effects["reverse"]["delta"] == 0
    scores["direct"] = noise[:-1]
    with pytest.raises(ValueError):
        list(mc.effects(scores))


def test_changed_sixth_panel_and_head_fail_before_scoring(tmp_path):
    root = tmp_path / "quality/margin-images"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text('{"subject_slices":{"val":[0,2000]}}')
    with pytest.raises(ValueError, match="Sixth draw"):
        mc._panel(tmp_path, "margin", 42)
    folder = tmp_path / "quality/margin-digi/seed-42"
    folder.mkdir(parents=True)
    (folder / "reverse.npz").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="Unexpected reverse"):
        mc._head(tmp_path, 42, "reverse")


def test_sixth_draw_rejects_substitution_even_with_local_audit(tmp_path):
    import csv

    source = tmp_path / "quality/margin-images"
    source.mkdir(parents=True)
    lock = mc.REPORT / "digi/manifest.json"
    (source / "manifest.json").write_bytes(lock.read_bytes())
    base = tmp_path / "quality/margin-fresh"
    base.mkdir()
    vectors = base / "seed-42.npz"
    vectors.write_bytes(b"different draw")
    with (mc.REPORT / "digi/vectors.csv").open() as stream:
        expected = next(row for row in csv.DictReader(stream) if row["seed"] == "42")
    expected["vectors"] = mc.image_train.sha(vectors)
    mc.metric_study._save(base / "audit.csv", [expected])
    with pytest.raises(ValueError, match="Invalid A0"):
        mc._panel(tmp_path, "margin", 42)
