"""No-change control for the panel-wise matched cosine ROC."""

import csv
from pathlib import Path

import numpy as np
import pytest

from face.studies.pose_headroom import compare, gains, summary


def test_copy_can_gain_true_accepts_on_a_flat_false_accept_interval():
    pos = np.array([0.9, 0.85, 0.7, 0.6, 0.5])
    neg = np.array([0.96, 0.8, 0.8, 0.6])
    rp = np.array([True, False, True, True, False])
    rn = np.array([True, False, False, True])
    row = gains(compare(pos, neg, 0.9, rp, rn))
    # The raw boundary is 0.8. The routed one is 0.6, excluding the tied
    # genuine at 0.6. The 0.85 genuine keeps its original negative decision.
    assert row["raw_fa"] == row["gated_fa"] == row["direct_fa"] == 1
    assert row["direct_ta"] == 1
    assert row["raw_extra_ta"] == row["gated_extra_ta"] == 1
    assert row["gated_gain_pp"] == 20


def test_no_routed_impostors_preserves_the_original_genuine_decisions():
    pos, neg = np.array([0.9, 0.8]), np.array([0.7, 0.6])
    row = gains(compare(pos, neg, 0.9, pos >= 0.8, neg >= 0.8))
    assert row["eligible_budget"] == row["direct_fa"] == 0
    assert row["raw_extra_ta"] == 1
    assert row["gated_extra_ta"] == 0


def test_published_headroom_totals_match_the_paired_panels():
    root = Path(__file__).resolve().parents[1] / "reviews" / "manifold" / "headroom"
    with (root / "panels.csv").open(encoding="utf-8") as f:
        panels = [
            {
                k: v if k in ("dataset", "pool") else int(v)
                for k, v in row.items()
                if not k.endswith(("_gain_pp", "_extra_ta"))
            }
            for row in csv.DictReader(f)
        ]
    assert len(panels) == 160
    for row in panels:
        assert row["raw_fa"] == row["gated_fa"] == row["direct_fa"]
        assert min(row["raw_ta"], row["gated_ta"]) >= row["direct_ta"]
    with (root / "summary.csv").open(encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in row.items()} for row in summary(panels)
        ]
    with pytest.raises(ValueError, match="Incomplete panel"):
        list(summary(panels[:-1]))
