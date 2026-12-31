"""Cross-check graph pathways, spherical geometry and the equal-view controls."""

import numpy as np
import pytest

from face.studies.pose_bridge import trace
from face.studies.pose_contrast import matrices
from face.studies.pose_fei_graph import panel_scores
from face.studies.pose_templates import unit
from face.studies.pose_turn import analyze, towards, transport


def test_directional_evidence_reconstructs_full_walk_and_pair_odds():
    rng = np.random.default_rng(8991)
    z = unit(rng.normal(size=(16, 1, 64)) + rng.normal(size=(16, 13, 64)) * 0.12)
    for side, pair in enumerate(((2, 4), (9, 7))):
        parts = trace(z, side, pair)
        full = panel_scores(z, pair)
        for key in ("sym_a0", "h2_sym"):
            expected = full[key][side * 16 : (side + 1) * 16]
            same, different, share = parts[key]
            np.testing.assert_allclose(same, expected.diagonal(), atol=1e-12)
            np.testing.assert_allclose(
                different.ravel(), expected[~np.eye(16, dtype=bool)], atol=1e-12
            )
            assert ((share >= 0) & (share <= 1 + 1e-12)).all()
        rev = trace(z, side, pair[::-1])
        np.testing.assert_allclose(parts["order"] + rev["order"], 1)
        assert parts["components"][:, 2].sum() == 16


def test_log_and_parallel_transport_preserve_lengths_and_tangency():
    x, y, z = unit(np.random.default_rng(98).normal(size=(3, 8, 12)))
    v = towards(x, y)
    r = np.linalg.norm(v, axis=1, keepdims=True)
    np.testing.assert_allclose(np.cos(r) * x + np.sinc(r / np.pi) * v, y, atol=1e-12)
    moved = transport(v, x, z)
    np.testing.assert_allclose((moved * z).sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(transport(moved, z, x), v, atol=1e-12)
    with pytest.raises(ValueError, match="Antipodal"):
        towards(x, -x)


def test_cross_series_counts_and_direction_controls():
    z = unit(np.random.default_rng(7).normal(size=(15, 2, 13, 24)))
    records, directions = analyze(z)
    assert len(records) == 14 and len(directions) == 24
    for r in records:
        assert r["decisions"] == (120 if r["condition"] == "outside" else 180)
    for r in directions:
        assert r["decisions"] == (30 if r["method"].endswith("difference") else 60)


def test_signed_contrast_is_exact_and_reversal_preserves_template_baseline():
    a, b, c, d = unit(np.random.default_rng(238).normal(size=(4, 8, 16)))
    direct = matrices(a, b, c, d)
    reverse = matrices(a, b, d, c)
    np.testing.assert_allclose(direct["aligned"], (a @ c.T + b @ d.T) * 0.5)
    np.testing.assert_allclose(direct["swapped"], reverse["aligned"])
    np.testing.assert_allclose(direct["difference"], -reverse["difference"])
    np.testing.assert_allclose(direct["mean_dot"], (direct["aligned"] + direct["swapped"]) / 2)
    for name in ("mean", "best_assignment"):
        np.testing.assert_allclose(direct[name], reverse[name])
