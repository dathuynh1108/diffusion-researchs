"""Check the late-study sensitivity analysis on paired toy draws."""

import csv

import numpy as np
import pytest

from face.studies import image_sensitivity as study


def test_repeated_seed_resampling_preserves_shared_owner_draw():
    rows = np.tile(np.arange(study.REPS + 1), (4, 1)).astype(float)
    rows[:, 0] = (1, 2, 3, 4)
    results = {r["mode"]: r for r in study.sensitivity("tar_1000", rows)}
    assert results["locked"]["reps"] == 1000
    assert results["locked"]["ci95_high"] == pytest.approx(975.025)
    assert results["extended"]["delta"] == 2.5
    assert results["omit_42"]["delta"] == 3
    assert results["omit_45"]["delta"] == 2
    for key in ("ci95_low", "ci95_high"):
        assert results["resample_seeds"][key] == results["extended"][key]


def test_resample_entire_seed_pairs():
    rows = np.repeat(np.arange(4)[:, None], study.REPS + 1, axis=1)
    data = {r["mode"]: r for r in study.sensitivity("tar_1000", rows)}
    assert data["extended"]["ci95_low"] == data["extended"]["ci95_high"] == 1.5
    assert data["resample_seeds"]["ci95_low"] < 1.5
    assert data["resample_seeds"]["ci95_high"] > 1.5


@pytest.mark.parametrize(
    "bad", [np.zeros((3, study.REPS + 1)), np.full((4, study.REPS + 1), np.nan)]
)
def test_reject_missing_seed_or_nonfinite(bad):
    with pytest.raises(ValueError):
        list(study.sensitivity("tar_1000", bad))


def test_paths_and_paired_direction(monkeypatch, tmp_path):
    original = tmp_path / "original"
    switched = tmp_path / "switched"
    out = tmp_path / "report.csv"

    def score(path, reps, five):
        assert reps == 10_000 and five
        full = path.parents[1] == original
        assert path.name == ("A5v2.npz" if full else "A3.npz")
        return {k: np.full(reps + 1, 0.8 if full else 0.7) for k in study.METRICS}

    monkeypatch.setattr(study.image_report, "_score", score)
    with pytest.raises(ValueError):
        study.run(original, original, out, True)
    study.run(original, switched, out, True)
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 28
    assert all(float(r["delta"]) == pytest.approx(0.1) for r in rows)
    with pytest.raises(FileExistsError):
        study.run(original, switched, out, True)
