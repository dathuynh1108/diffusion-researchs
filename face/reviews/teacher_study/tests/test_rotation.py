"""Closed-form and synthetic checks, without the frozen panel."""

import numpy as np
from face.reviews.teacher_study.analysis import rotation, transfer
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from numpy.testing import assert_allclose, assert_array_equal


def panel(d, n=20):
    rng = np.random.default_rng(871)
    z = unit(rng.normal(size=(n, 1, d)) + 1.7 * rng.normal(size=(n, 14, d)))
    return Panel(z, rng.uniform(-90, 90, (n, 14)))


def test_uniform_tangent_in_four_dimensions_and_strict_tie():
    # A coordinate on the 2-sphere is uniform on [-1,1].
    t = next(rotation.turns(panel(4)))
    old = t.probes @ t.front.T
    mean = old * t.cosine
    radius = t.sine * np.sqrt(1 - old**2)
    for cut in (-0.2, 0, 0.75):
        expected = np.clip(0.5 + (mean - cut) / (2 * radius), 0, 1)
        assert_allclose(rotation.isotropic(t, old, cut), expected, atol=1e-12)
    pole = np.ones_like(old)
    assert not rotation.isotropic(t, pole, t.cosine).any()


def test_transport_matches_explicit_vectors_and_sorted_pose():
    p = panel(12, 27)
    turn = next(rotation.turns(p[:7]))
    fit = next(rotation.turns(p[7:]))
    old = turn.probes @ turn.front.T
    scores, nearest = rotation.transported(turn, fit, old)
    for i, u in enumerate(turn.front):
        delta = fit.pose - turn.pose[i]
        assert_array_equal(nearest[i], np.argsort(np.linalg.norm(delta, axis=1))[:10])
        for j, (w, v) in enumerate(zip(fit.front, fit.direction, strict=True)):
            vector = v - v @ u / (1 + w @ u) * (u + w)
            assert_allclose(vector @ u, 0, atol=1e-12)
            assert_allclose(vector @ vector, 1)
            result = u * turn.cosine[i] + vector * turn.sine[i]
            assert_allclose(scores[:, i, j], turn.probes @ result, atol=1e-12)


def test_six_fresh_pairs_preserve_angle_and_direction():
    p = panel(18)
    t = next(rotation.turns(p))
    variants = list(rotation.own_fronts(t, p.z[:, 4:8]))
    assert len(variants) == 6
    assert_allclose(np.linalg.norm(variants, axis=2), 1)
    for rotated in variants:
        assert_allclose((t.front * rotated).sum(1), t.cosine)
    # Two replacement fronts equal to the original two profiles reproduce FPP.
    repeated = next(rotation.own_fronts(t, p.z[:, 10:12]))
    assert_allclose(repeated, t.mixed, atol=1e-12)


def test_full_synthetic_panel_against_transfer():
    data = {"synthetic": panel(512, 474)}
    rows = rotation.run(data)
    assert len(rows) == 10
    refs = {
        (r["rule"], r["method"]): r
        for r in transfer.run(data)
        if r["case"] == "extra" and r["denom"] == 10000
    }
    for r in rows:
        a = refs[r["rule"], "add_front"]
        b = refs[r["rule"], "add_profile"]
        assert_allclose(r["front_cut"], a["threshold"], atol=1e-14)
        assert_allclose(r["mixed_cut"], b["threshold"], atol=1e-14)
        assert 0 <= r["shared_new_fa"] <= r["new_fa"] <= r["fa"]
        assert 0 <= r["tp"] <= 2720
        if r["method"] == "real":
            assert r["fa"] == b["fa"] and r["tp"] == b["tp"]
            assert r["new_fa"] == r["shared_new_fa"]
