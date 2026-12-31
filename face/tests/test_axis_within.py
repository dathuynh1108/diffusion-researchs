"""Cross-check local ROC bootstrap against dense enumeration of repeated labels."""

import numpy as np
import pytest

from face.studies.axis_within import ColumnTail


@pytest.mark.parametrize("n,limit", [(9, 100), (150, 42)])
def test_columns_match_repeated_probe_labels(n, limit):
    rng = np.random.default_rng(113)
    views = rng.normal(size=(4, n, n))
    views[:, 0, 0] = 100
    views[:, 1:, 1:] = np.round(views[:, 1:, 1:], 1)
    table = ColumnTail(n, limit)
    for x in views:
        table.add(x)
    table.prepare()
    assert 0 not in table.active
    for _ in range(24):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        if w.max() == n:
            continue
        far = 0.01
        got = table.accepts(w, far)
        for j in np.flatnonzero(w):
            counts = w.copy()
            counts[j] = 0
            impostors = np.repeat(views[:, :, j], counts, axis=1).flatten()
            boundary = np.sort(impostors)[::-1][int(far * len(impostors))]
            assert np.array_equal(got[:, j], views[:, j, j] > boundary)


def test_within_interval_is_consistent_with_joint_scoring():
    import csv
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "reviews/robust/audit"
    result = json.loads((root / "within.json").read_text())
    with (root / "conditional.csv").open() as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    for field in ("correct", "fix", "broken", "labels_better", "labels_worse"):
        assert result[field] == int(rows["full"][field])
    assert result["mean_correct"] == int(rows["mean"]["correct"])
