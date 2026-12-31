"""Synthetic coverage interventions and checks of the published aggregate tables."""

import csv
from pathlib import Path

import numpy as np
import pytest
from face.reviews.teacher_study.analysis import cross, gallery, support
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from numpy.testing import assert_allclose, assert_array_equal


def synthetic(n):
    rng = np.random.default_rng(956)
    return unit(rng.normal(size=(n, 1, 24)) + rng.normal(size=(n, 14, 24)))


def test_reference_slots_and_owner_order_are_identical_across_scoring_paths():
    z, donors = np.split(synthetic(16), 2)
    mask = np.arange(8) % 2 == 0
    refs = np.vstack(
        [(z if inside else donors)[i, 4:10] for i, inside in enumerate(mask)]
    )
    p = z[:, 10:14].swapaxes(0, 1)
    f = z[:, :4].swapaxes(0, 1)
    enrolled = f + np.where(mask[:, None], z[:, 4:10].sum(1), 0)
    scores, second = gallery.roster(z, donors, mask)
    x, mu, first, support2 = support.prepare(z, donors, mask)
    assert set(scores) == {"h2", "h3", "centroid", "gate", "cosine", "labeled"}
    assert all(s.shape == (4, 4, 8, 8) for s in scores.values())
    assert_array_equal(x, np.concatenate([p, f]))
    sim = x @ refs.T
    expected = np.sort(sim)[..., -2]
    assert_allclose(support2, expected)
    assert_allclose(second, expected.reshape(2, 4, 8).transpose(0, 2, 1).ravel())
    assert_array_equal(first, refs[sim.argmax(-1)])
    assert_allclose(
        scores["gate"],
        np.minimum(expected[:4, None, :, None], expected[None, 4:, None, :]),
    )
    assert_allclose(scores["cosine"], np.einsum("pid,fjd->pfij", p, f), atol=1e-14)
    assert_allclose(
        scores["labeled"], np.einsum("pid,fjd->pfij", p, unit(enrolled)), atol=1e-14
    )
    assert_allclose(
        scores["centroid"], np.einsum("pid,fjd->pfij", mu[:4], mu[4:]), atol=1e-14
    )
    with pytest.raises(ValueError):
        gallery.roster(z, donors[:-1], mask)
    with pytest.raises(ValueError):
        gallery.roster(z, donors, mask.astype(int))


def test_cross_is_exactly_half_a_displacement_interaction_below_dose():
    z, donors = np.split(synthetic(16), 2)
    x, mu, first, _ = support.prepare(z, donors, np.ones(8, dtype=bool))
    # Include support exactly equal to the gate, and all four endpoint states.
    second = np.tile([0.25, 0.50, 0.75, 1.0], (8, 2))
    base, side = support.measures((x, mu, first, second), 0.5)
    assert set(np.unique(side)) == {0, 1, 2, 3}
    passed = second > 0.5
    expected_side = (
        passed[:4, None, :, None].astype(int) + 2 * passed[None, 4:, None, :]
    )
    assert_array_equal(side, expected_side)
    u, v = x[:4, None, :, None], x[None, 4:, None, :]
    shift = np.where(passed[..., None], unit(x + mu) - x, 0)
    a, b = shift[:4, None, :, None], shift[None, 4:, None, :]
    raw = (u * v).sum(-1)
    linear = (a * v + u * b).sum(-1)
    product = (a * b).sum(-1)
    assert np.any(abs(product) > 1e-3)
    assert_array_equal(product[side != 3], 0)
    actual = cross.contrast(base)
    assert_allclose(actual["independent"], raw + linear + product, atol=1e-14)
    assert_allclose(actual["no_interaction"], raw + linear, atol=1e-14)
    assert_allclose(actual["cross"], raw + linear / 2, atol=1e-14)
    assert_allclose(2 * (actual["dose"] - actual["cross"]), product, atol=1e-14)
    assert_allclose(
        base["both"], np.where(side == 3, actual["independent"], raw), atol=1e-14
    )


def test_four_disjoint_blocks_of_118_and_two_unused_owners(monkeypatch):
    z = synthetic(474)
    z[472:] = np.nan
    calls = []

    def checked_prepare(endpoints, donors, mask):
        start = 0 if np.shares_memory(endpoints, z[:118]) else 236
        assert_array_equal(endpoints, z[start : start + 118])
        assert_array_equal(donors, z[start + 118 : start + 236])
        calls.append((start, mask.copy()))
        # Four owners from each half suffice for this routing test.
        ix = [0, 1, 2, 3, 59, 60, 61, 62]
        return support.prepare(endpoints[ix], donors[ix], mask[ix])

    monkeypatch.setattr(cross, "prepare", checked_prepare)
    assert [name for name, _, _ in cross.cases(z)] == [
        "full",
        "half",
        "complement",
        "external",
    ]
    full = np.ones(118, dtype=bool)
    half = np.arange(118) < 59
    for start in (0, 236):
        expected = [full, half, ~half, ~full]
        if start == 0:
            expected.insert(0, ~full)
        assert_array_equal([m for i, m in calls if i == start], expected)


def test_matched_uses_only_in_gate_false_accepts_and_leaves_ties_out():
    z = np.array([[8, 7, 7], [9, 7, 5], [9, 8, 3]])
    gate = np.array([[1, 1, 1], [0, 1, 1], [0, 1, 0]], dtype=bool)
    base = np.array([[0, 1, 1], [0, 1, 0], [1, 0, 1]], dtype=bool)
    a, t = gallery.matched(z, gate, base)
    # Budget 2 inside gate. Only one impostor above the tied boundary.
    assert t == 7
    assert_array_equal(a, [[1, 0, 0], [0, 0, 0], [1, 1, 1]])
    assert gallery.count_difference(a, base) == (2, 3)
    empty, t = gallery.matched(z, np.eye(3, dtype=bool), base)
    assert t is None
    assert_array_equal(empty, base)
    every, t = gallery.matched(z, gate, ~np.eye(3, dtype=bool))
    assert t is None
    assert_array_equal(every, gate | ~np.eye(3, dtype=bool))
    zero, t = gallery.matched(z, gate, np.zeros_like(base))
    assert t == 8 and not zero.any()


def test_transfer_worst_cal_and_roc_use_different_first_excluded_negatives():
    s = np.array([[4, 9, 8], [6, 6, 6], [4, 3, 8]])
    cal = [{"m": s - 2}, {"m": s + 2}]
    for rule, expected in (("transfer", 4), ("worst_cal", 8), ("roc", 6)):
        [(name, t, decisions)] = cross.decisions(cal, {"m": s}, 3, rule)
        assert name == "m" and t == expected
        assert_array_equal(decisions, s > expected)
    with pytest.raises(ValueError):
        list(cross.decisions(cal, {"m": s}, 3, "invalid"))


def test_synthetic_transfer_uses_raw_full_cut_while_roc_matches_inside_gate():
    z = synthetic(52)
    cal, donors, test, others = np.split(z, 4)
    panel = {"synthetic": Panel(z, np.zeros(z.shape[:2]))}
    rows, _ = gallery.run(panel)
    full = np.ones(len(cal), dtype=bool)
    _, ext = gallery.roster(cal, donors, ~full)
    reference, _ = gallery.roster(cal, donors, full)
    half, _ = gallery.roster(test, others, np.arange(len(test)) < len(test) // 2)
    gate = half["gate"] > np.sort(ext)[-2]
    neg = ~np.eye(len(test), dtype=bool)
    assert gate.any() and not gate.all()
    for rule, source in (("transfer", reference), ("roc", half)):
        (row,) = [
            r
            for r in rows
            if r["rule"] == rule
            and r["coverage"] == "half"
            and r["method"] == "centroid"
            and r["routed"]
            and r["denom"] == 1000
        ]
        # 16 * 13 * 12 impostors give a global budget of two.
        direct = half["cosine"] > np.sort(source["cosine"][..., neg].ravel())[-3]
        if rule == "transfer":
            threshold = np.sort(reference["centroid"][..., neg].ravel())[-3]
        else:
            budget = (direct & gate & neg).sum()
            threshold = np.sort(half["centroid"][gate & neg])[-budget - 1]
        expected = np.where(gate, half["centroid"] > threshold, direct)
        assert row["threshold"] == threshold
        assert row["tp"] == expected[..., ~neg].sum()
        assert row["fa"] == expected[..., neg].sum()


def read_rows(name, expected):
    path = Path(__file__).resolve().parents[1] / "results" / "gallery" / f"{name}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == expected
    return rows


def key(row):
    return row["encoder"], row["coverage"], row["rule"], row["denom"]


def test_published_disagreements_and_routing_budgets():
    rows = read_rows("rates", 256)
    lookup = {(*key(r), r["method"], r["routed"]): r for r in rows}
    assert len(lookup) == len(rows)
    for r in rows:
        base = lookup[*key(r), "cosine", "False"]
        assert int(r["tp"]) - int(base["tp"]) == int(r["fixed"]) - int(r["lost"])
        if r["rule"] == "roc":
            assert int(r["fa"]) <= 220896 // int(r["denom"])
        else:
            full = lookup[
                r["encoder"], "full", "transfer", r["denom"], r["method"], "False"
            ]
            assert full["threshold"] == r["threshold"]
    for r in read_rows("context", 32):
        for label, count, total in (
            ("genuine", "tp", 1888),
            ("impostor", "fa", 220896),
        ):
            diff = int(r[label + "_disagreements"])
            assert float(r[label + "_min_error"]) == pytest.approx(diff / (2 * total))
            a, b = [
                int(
                    lookup[
                        r["encoder"],
                        c,
                        "transfer",
                        r["denom"],
                        r["method"],
                        r["routed"],
                    ][count]
                )
                for c in ("full", "external")
            ]
            assert abs(a - b) <= diff <= min(a + b, 2 * total - a - b)
            assert (diff - a + b) % 2 == 0


def test_published_endpoint_partitions_and_dose_contrasts():
    support_rows = read_rows("support", 384)
    table = {(*key(r), r["method"]): r for r in support_rows}
    assert len(table) == len(support_rows)
    sides = read_rows("sides", 384)
    for k in {key(r) for r in support_rows}:
        for pos, label, total in (("True", "tp", 1888), ("False", "fa", 220896)):
            block = [r for r in sides if key(r) == k and r["genuine"] == pos]
            assert sorted(r["side"] for r in block) == ["both", "f", "neither", "p"]
            assert sum(int(r["n"]) for r in block) == total
            assert sum(int(r["before"]) for r in block) == int(
                table[*k, "cosine"][label]
            )
            assert sum(int(r["after"]) for r in block) == int(
                table[*k, "independent"][label]
            )
            for r in block:
                assert int(r["after"]) - int(r["before"]) == int(r["gained"]) - int(
                    r["lost"]
                )
    rows = read_rows("cross", 336)
    cross_rows = {(*key(r), r["method"]): r for r in rows}
    assert len(cross_rows) == len(rows)
    for idx, r in cross_rows.items():
        dose = cross_rows[*key(r), "dose"]
        assert int(r["fa"]) - int(dose["fa"]) == int(r["new_fa_vs_dose"]) - int(
            r["lost_fa_vs_dose"]
        )
        assert int(r["tp"]) - int(dose["tp"]) == int(r["ta_plus_vs_dose"]) - int(
            r["ta_minus_vs_dose"]
        )
        if idx in table:
            assert all(table[idx][k] == r[k] for k in table[idx])


def test_synthetic_support_and_cross_keep_the_same_operating_points():
    z = synthetic(52)
    panel = {"example": Panel(z, np.zeros(z.shape[:2]))}
    summary, parts = support.run(panel)
    rows = cross.run(panel)
    assert (len(summary), len(parts), len(rows)) == (192, 192, 168)
    reference = {(*key(r), r["method"]): r for r in summary}
    common = [r for r in rows if (*key(r), r["method"]) in reference]
    assert len(common) == 96
    for r in common:
        expected = reference[*key(r), r["method"]]
        assert all(r[k] == v for k, v in expected.items())
    for r in rows:
        assert r["genuine"] == 16 * 13
        assert r["impostors"] == 16 * 13 * 12
        assert (r["mean_interaction_fa"] is None) == (r["fa"] == 0)
        if r["rule"] == "roc":
            assert r["fa"] == r["impostors"] // r["denom"]


def test_repeated_assignments_and_summary_agree():
    from face.reviews.teacher_study.analysis.summarize import aggregate

    folder = Path(__file__).resolve().parents[1] / "results" / "gallery"
    with (folder / "resplit.csv").open() as f:
        raw = list(csv.DictReader(f))
    with (folder / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(raw) == 3200
    assert len(summary) == 320
    assert [{k: str(v) for k, v in r.items()} for r in aggregate(raw)] == summary
    for r in raw:
        if r["rule"] == "roc":
            assert int(r["fa"]) <= int(r["impostors"]) // int(r["denom"])
        assert 0 <= int(r["tp"]) <= int(r["genuine"]) == 1888
        assert int(r["impostors"]) == 220896
