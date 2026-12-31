"""Independent checks of endpoint normalization, spectral claims and rate counts."""

import numpy as np
import pytest

from face.studies.connectivity import TEMPERATURE, edges, reference_scores
from face.studies.connectivity_rates import CALIBRATION, PANELS, RateCheck
from face.studies.path_audit import (
    METHODS,
    StratifiedRates,
    ranked,
    scores,
    stress,
    unit,
)


def vectors():
    rng = np.random.default_rng(2032)
    x = rng.standard_normal((24, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x[:13], x[13:]


def test_factorization_against_original_walk_and_its_reverse():
    q, r = vectors()
    actual, _ = scores(q, r, k=6)
    original, _ = reference_scores(q, r, seed=5, k=6)
    links, _, _ = edges(q, r, k=6)
    d = links.sum(axis=1)
    assert set(actual) == set(METHODS)
    assert not np.allclose(original["h3"], original["h3"].T)
    for key, expected in (
        ("cosine", original["cosine"]),
        ("centroid", original["weighted_centroid"]),
        ("h3", original["h3"]),
        ("h3_sym", np.sqrt(original["h3"] * original["h3"].T)),
        ("h3_flat", original["h3"] / d),
        ("h3_flat", original["h3"].T / d[:, None]),
    ):
        np.testing.assert_allclose(actual[key], expected, rtol=1e-11, atol=1e-16)
    for name, raw in (
        ("h2_unit", original["h2"]),
        ("h3_unit", original["h3"]),
        ("h4_unit", original["h4"]),
        ("lazy_unit", original["h2"] + original["h3"]),
    ):
        symmetric = raw / d
        norm = np.sqrt(symmetric.diagonal())
        np.testing.assert_allclose(actual[name], symmetric / norm / norm[:, None], atol=1e-13)


def test_unit_gram_controls_are_psd_and_reference_order_invariant():
    q, r = vectors()
    base, _ = scores(q, r, k=6)
    shuffled, _ = scores(q[::-1], r[::-1], k=6)
    for name, matrix in base.items():
        np.testing.assert_allclose(matrix, shuffled[name][::-1, ::-1], atol=1e-12)
        if name not in {"cosine", "centroid"}:
            assert matrix.min() >= 0
        if name in {"h3", "h3_sym", "h3_flat", "h3_unit"}:
            continue
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        np.testing.assert_allclose(matrix.diagonal(), 1)
        assert np.linalg.eigvalsh(matrix)[0] >= -1e-12


def test_positive_diagonal_does_not_imply_cosine_geometry():
    # Two queries link to the same two references with weights (3,1) and (1,3).
    # On those references the graph swaps the weights and both degrees are six.
    u = TEMPERATURE * np.log(3)
    v = -np.sqrt(1 - u**2)
    q = np.array([[u, 0, v], [0, u, v]])
    result, stats = scores(q, np.eye(3), k=2)
    np.testing.assert_allclose(result["h3_unit"], [[1, 5 / 3], [5 / 3, 1]])
    assert stats["min_eigenvalue"] == pytest.approx(-2 / 3)
    assert stats["negative_eigenvalues"] == 1
    assert stats["negative_energy"] == pytest.approx(1 / 17)
    assert stats["above_one"] == 1
    assert stats["max_entry"] == pytest.approx(5 / 3)
    for bad in (0, -1):
        with pytest.raises(ValueError, match="self-normalization"):
            unit(np.diag([1.0, bad]))


def test_appending_queries_dilutes_raw_paths_but_preserves_reference_only_scores():
    q, r = vectors()
    small, _ = scores(q[:6], r, k=6)
    large, _ = scores(q, r, k=6)
    for key in ("h3", "h3_flat", "h3_sym"):
        difference = small[key] - large[key][:6, :6]
        assert difference.min() >= -1e-14
        assert difference.max() > 1e-10
    for key in ("cosine", "centroid", "link_cosine", "inductive_h4", "inductive_lazy"):
        np.testing.assert_allclose(small[key], large[key][:6, :6], atol=1e-12)


def test_tied_ranking_and_custom_method_validation():
    matrix = np.array([[0, 1, 2], [0, 0, 0], [0, 1, 0]])
    triples = np.array([[0, 1], [2, 0], [1, 2]])
    assert ranked(matrix, triples) == 0.75
    for invalid in ((), ("h3", "h3")):
        with pytest.raises(ValueError, match="distinct"):
            RateCheck(invalid)
    with pytest.raises(ValueError, match="missing_method"):
        RateCheck(["missing_method"]).add(0, {"h3": matrix}, np.array([0, 0, 1]))


def test_strata_partition_custom_method_counts_at_one_strict_cutoff_per_method():
    labels = np.repeat(np.arange(6), 2)
    flags = labels < 3
    methods = ("forward", "other")
    checks = StratifiedRates(iter(methods))
    with pytest.raises(ValueError, match="calibration"):
        checks.thresholds()
    matrix = np.full((12, 12), 0.5)
    for i in range(CALIBRATION):
        checks.add(i, {"forward": matrix, "other": np.ones_like(matrix)}, labels)
    cutoffs = checks.thresholds()
    assert cutoffs == {"forward": np.nextafter(0.5, np.inf), "other": np.nextafter(1.0, np.inf)}
    # Boundary ties must be rejected. The next representable value must be accepted.
    matrix[[0, 0, 0, 6, 6], [1, 2, 6, 0, 8]] = cutoffs["forward"]
    np.fill_diagonal(matrix, 1)
    strata = list(stress(labels, flags, matrix, cutoffs["forward"]))
    assert {r["group"]: (r["accepted"], r["pairs"]) for r in strata} == {
        "genuine_covered": (1, 6),
        "genuine_absent": (0, 6),
        "impostor_both": (1, 24),
        "impostor_one": (2, 72),
        "impostor_neither": (1, 24),
    }
    for i in range(CALIBRATION, PANELS):
        checks.add(i, {"other": np.ones_like(matrix), "forward": matrix}, labels)
    fwd, other = checks.results()
    assert (fwd["method"], other["method"]) == methods
    assert other["true_accepts"] == other["false_accepts"] == 0
    for kind, count in (("genuine", "true_accepts"), ("impostor", "false_accepts")):
        group = [row for row in strata if row["group"].startswith(kind)]
        n = PANELS - CALIBRATION
        assert fwd[count] == n * sum(row["accepted"] for row in group)
        assert fwd[f"{kind}_pairs"] == n * sum(row["pairs"] for row in group)
