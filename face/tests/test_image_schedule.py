"""Verify that the two switched models are paired with the original ArcFace."""

import csv

import numpy as np
import pytest

from face.studies import image_schedule as study


def test_compare_complete_schedules(tmp_path, monkeypatch):
    original = tmp_path / "original"
    late = tmp_path / "late"

    def score(path, reps, five):
        assert five and reps == 1000
        seed = int(path.parent.name.removeprefix("seed-"))
        gap = {(original, "A0"): 0, (late, "A0"): -0.1, (late, "A3"): 0.2}[
            path.parents[1], path.stem
        ]
        shared = np.random.default_rng(seed).uniform(0.2, 0.7, reps + 1)
        return {key: shared + gap for key in study.report.METRICS}

    monkeypatch.setattr(study.report, "_score", score)
    out = tmp_path / "schedule.csv"
    with pytest.raises(ValueError):
        study.run(original, original, out, True)
    study.run(original, late, out, True)
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 90
    for row in rows:
        expected = {"A5v2_then_A0": -0.1, "A5v2_then_A3": 0.2}[row["method"]]
        for key in ("delta", "ci95_low", "ci95_high"):
            assert float(row[key]) == pytest.approx(expected)
    with pytest.raises(FileExistsError):
        study.run(original, late, out, True)
