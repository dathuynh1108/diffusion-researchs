"""The secondary projection study reuses the same pilot rows for every block size."""

import csv

import numpy as np
import pytest

from face.studies import image_compact as study


def _unit(rng, shape):
    x = rng.normal(size=shape).astype("float32")
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_two_view_limits_and_paired_comparisons():
    rng = np.random.default_rng(12)
    x = _unit(rng, (20, 32, 12))
    fits = {label: (head, mass) for label, head, mass in study.heads(x, 5)}
    assert len(fits) == 16
    assert fits["move_2"][1] == 1
    assert 0 < fits["keep_8"][1] < 1
    assert fits["keep_8"][1] == fits["move_8_half"][1]
    z = x.astype("float64").reshape(-1, 12)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    for name, moment in (
        ("keep_2", z.T @ z),
        ("move_2", z.T @ z.reshape(-1, 2, 12)[:, ::-1].reshape(-1, 12)),
    ):
        axes = np.linalg.eigh((moment + moment.T) / 2)[1][:, -5:]
        w = fits[name][0].matrix
        np.testing.assert_allclose(w @ w.T, axes @ axes.T, atol=1e-6)
    with pytest.raises(ValueError):
        list(study.heads(x[:, :3], 5))
    scores = dict.fromkeys(fits, 0)
    scores.update(raw=0, move_2=2, move_8=4, keep_8=1, move_8_half=1)
    delta = dict(study.comparisons(scores))
    assert delta["gain_2 - gain_8"] == -1
    assert delta["gain_8 - gain_8_half"] == 2


def test_all_seed_reports_reload_heads_and_pair_the_same_draw(monkeypatch, tmp_path):
    for module, key, value in (
        (study, "TRAIN_SHAPE", (6, 32, 12)),
        (study, "WIDTH", 4),
        (study.report, "SHAPE", (6, 10, 12)),
        (study.report, "DRAWS", 6),
    ):
        monkeypatch.setattr(module, key, value)
    rng = np.random.default_rng(42)
    for seed in study.report.SEEDS:
        folder = tmp_path / f"seed-{seed}"
        folder.mkdir()
        np.save(folder.with_suffix(".npy"), _unit(rng, study.TRAIN_SHAPE))
        np.savez(
            folder / "A0.npz",
            val=_unit(rng, study.report.SHAPE),
            test=_unit(rng, study.report.SHAPE),
        )
    out = tmp_path / "report"
    heads = tmp_path / "heads"
    study.run(tmp_path, tmp_path, heads, out)
    assert len(list(heads.glob("*/*.npz"))) == 4 * 16
    with (out / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 * 17
    with (out / "contrasts.csv").open() as f:
        contrasts = list(csv.DictReader(f))
    assert len(contrasts) == 5 * 21
    with pytest.raises(FileExistsError):
        study.run(tmp_path, tmp_path, heads, out)

    draws = np.broadcast_to(np.arange(7), (4, 5, 7)).astype(float).copy()
    draws[::2] *= -1
    mean_row = list(study._rows("contrast", draws))[-1]
    assert mean_row["log_tar_lo"] == mean_row["log_tar_hi"] == 0
