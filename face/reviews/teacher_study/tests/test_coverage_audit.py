"""Synthetic coverage, routing and cutoff checks. No cache is required."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.coverage_audit import METHODS, audit, run
from face.reviews.teacher_study.analysis.support import run as support


def test_coverage_and_gate_counts_are_distinct():
    mask = np.array([True, True, False])
    p = np.array([0, 1, 1])
    f = np.array([[0, 1, 0], [0, 1, 0]])
    side = p[None, None, :, None] + 2 * f[None, :, None, :]
    old = np.array([[np.diag([0.54, 0.89, 0.7]), np.diag([0.1, 0.8, 0.5])]])
    new = np.array([[np.diag([0.8, 0.55, 0.94]), np.diag([0.6, 0.54, 0.1])]])
    old[0, 0, 1, 2] = 0.5
    for slot, i, j in [(0, 0, 1), (0, 1, 0), (0, 0, 2), (1, 0, 1), (1, 2, 1)]:
        new[0, slot, i, j] = 0.7
    r = audit(old, new, 0.5, 0.6, mask, side)
    assert (r["tp_base"], r["tp_at_base"], r["tp_base_at_new"], r["tp"]) == (4, 5, 3, 2)
    assert r["fixed"] == 0 and r["lost"] == 2
    assert r["fa_new"] == r["fa"] == 5 and r["fa_base"] == 0
    assert (r["fa_cov1_gate0"], r["fa_cov1_gate2"], r["fa_cov2_gate1"]) == (1, 1, 3)
    assert (r["fa_gate_p_only"], r["fa_gate_f_only"]) == (1, 2)
    assert (r["fa_pass_covered"], r["fa_pass_outside"]) == (4, 1)
    assert (r["active_pairs"], r["active_unordered_pairs"], r["active_subjects"]) == (
        4,
        3,
        3,
    )
    assert (r["max_pair"], r["max_unordered_pair"], r["max_subject"]) == (2, 3, 4)
    assert r["max_probe"] == r["max_enrolled"] == 3


def test_full_pipeline_matches_original_support_settings():
    rng = np.random.default_rng(583)
    panel = {"fake": Panel(unit(rng.normal(size=(474, 14, 8))), np.zeros((474, 14)))}
    rows = run(panel)
    old, sides = support(panel)
    keys = ("encoder", "coverage", "rule", "method", "denom")

    def key(r):
        return tuple(r[k] for k in keys)

    expected = {
        key(r): r for r in old if r["method"] in METHODS and r["rule"] != "worst_cal"
    }
    assert len(rows) == len(expected) == 80
    assert set(map(key, rows)) == set(expected)
    for r in rows:
        assert all(r[k] == v for k, v in expected[key(r)].items())
        assert r["tp"] - r["tp_base"] == r["fixed"] - r["lost"]
        assert r["fa"] - r["fa_base"] == r["fa_new"] - r["fa_gone"]
        assert (
            r["fa_pass_covered"] + r["fa_pass_outside"]
            == r["fa_gate1"] + 2 * r["fa_gate2"]
        )
        if r["method"] == "cosine":
            assert r["tp_at_base"] == r["tp_base_at_new"] == r["tp"]
            assert r["fa_at_base"] == r["fa_base_at_new"] == r["fa"]
        for prefix, total in [("fa", "fa"), ("imp", "impostors")]:
            assert sum(r[f"{prefix}_cov{i}"] for i in range(3)) == r[total]
            for j in range(3):
                assert (
                    sum(r[f"{prefix}_cov{i}_gate{j}"] for i in range(3))
                    == r[f"{prefix}_gate{j}"]
                )
        if r["coverage"] in ("half", "complement"):
            assert r["imp_cov0"] == r["imp_cov2"] == 59 * 58 * 16
            assert r["imp_cov1"] == 2 * 59 * 59 * 16
        if r["method"] == "independent":
            parts = {
                s["side"]: s["after"]
                for s in sides
                if key(s) == key(r) and not s["genuine"]
            }
            assert [
                r["fa_gate0"],
                r["fa_gate_p_only"],
                r["fa_gate_f_only"],
                r["fa_gate2"],
            ] == [parts[k] for k in ("neither", "p", "f", "both")]


def test_single_gate_can_belong_to_the_uncovered_endpoint():
    # Only the probe is covered, only the frontal endpoint passes.
    mask = np.array([True, False])
    side = np.array([[[[0, 2], [0, 2]]]])
    z = np.array([[[[0.25, 0.75], [0.5, 0.25]]]])
    row = audit(z, z, 0.5, 0.5, mask, side)
    assert row["fa"] == row["fa_cov1_gate1"] == 1
    assert row["fa_pass_outside"] == 1 and row["fa_pass_covered"] == 0
    zero = audit(z, z, 0.75, 0.75, mask, side)
    assert zero["max_subject"] == zero["max_pair"] == zero["fa"] == 0
