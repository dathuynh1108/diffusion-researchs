"""Exact matched thresholds, including zero budgets, ties and public aggregate replay."""

import csv
from pathlib import Path

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.paired import aggregate
from face.reviews.teacher_study.analysis.rethreshold import compare


def test_strict_roc_with_boundary_ties():
    a = np.array([1, 2, 2, 4, 0, 2, 2, 5])
    pos = np.arange(8) < 4
    assert compare(a, pos, 2, 2) == {
        "tp_at_fa": 1,
        "fa_used": 1,
        "fa_at_tp": 3,
        "tp_used": 3,
    }
    assert compare(a, pos, 0, 0) == {
        "tp_at_fa": 0,
        "fa_used": 0,
        "fa_at_tp": 0,
        "tp_used": 0,
    }
    assert compare(a, pos, 4, 4) == {
        "tp_at_fa": 4,
        "fa_used": 4,
        "fa_at_tp": 3,
        "tp_used": 4,
    }
    with pytest.raises(ValueError):
        compare(a, pos, -1, 4)


def test_paired_rates_and_unchanged_splits():
    base = Path(__file__).resolve().parents[1] / "results/gallery"

    def read(name):
        with (base / name).open() as f:
            return list(csv.DictReader(f))

    raw = read("rethreshold.csv")
    assert len(raw) == 1440
    assert [{k: str(v) for k, v in r.items()} for r in aggregate(raw)] == read(
        "paired.csv"
    )
    key = lambda r: tuple(
        r[k] for k in ("encoder", "trial", "denom", "coverage", "method")
    )
    original = {
        key(r): r
        for name in ("masking.csv", "agreement.csv")
        for r in read(name)
        if r["rule"] == "worst_cal"
    }
    for row in raw:
        assert 0 <= int(row["fa_cov1_at_fa"]) <= int(row["fa_used"])
        assert 0 <= int(row["fa_cov1_at_tp"]) <= int(row["fa_at_tp"])
        assert row["tp_used"] == row["target_tp"]
        assert row["fa_used"] == row["target_fa"]
        if row["coverage"] not in {"quarter", "remaining"}:
            assert all(original[key(row)][k] == row[k] for k in ("tp", "fa", "fa_cov1"))
        if row["method"] == "cross_second":
            # Lowering a transferred cutoff down to the next impostor can recover extra genuine pairs.
            assert row["fa_cov1_at_fa"] == row["fa_cov1"]
            assert int(row["tp_at_fa"]) >= int(row["tp"])
            assert int(row["fa_at_tp"]) <= int(row["fa"])
