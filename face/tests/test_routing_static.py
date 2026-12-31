"""Part 4 static scores and frozen versus matched gate decisions."""

import numpy as np
import pytest

from face.studies.connectivity import edges
from face.studies.path_audit import POOLS
from face.studies.routing_static import METHODS, counts, scores, verify


def test_reference_only_formula_and_pair_invariance_to_query_batch():
    x = np.random.default_rng(2034).standard_normal((24, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q, r = x[:10], x[10:]
    full = scores(q, r, k=8)
    pair = scores(q[:2], r, k=8)
    w, g, _ = edges(q, r, k=8)
    for name, degree in (("h3_static", g.sum(1)), ("h3_sym", g.sum(1) + w.sum(0))):
        weights = w / np.sqrt(w.sum(1, keepdims=True)) / degree
        np.testing.assert_allclose(full[name], weights @ g @ weights.T, rtol=1e-12)
    for name in ("cosine", "centroid", "h3_static"):
        np.testing.assert_allclose(full[name][:2, :2], pair[name], rtol=1e-12)
    assert full["h3_sym"][0, 1] < pair["h3_sym"][0, 1]


def test_both_endpoint_gate_and_separate_routed_impostor_budget():
    labels = np.array([0, 0, 1, 1])
    eligible = np.array([True, True, True, False])
    # The two routed impostor pairs both miss the fixed cutoff. One outranks the
    # other, so matching the one-pair budget admits two directed impostor scores.
    direct = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]])
    other = np.array([[0, 0.8, 0.7, 1], [0.8, 0, 0.1, 0], [0.7, 0.1, 0, 0], [1, 0, 0, 0]])
    values = {k: direct if k == "cosine" else other for k in METHODS}
    rows = list(counts(values, labels, eligible, dict.fromkeys(METHODS, 0.8)))
    cosine, *routed = rows
    assert cosine["accepted_impostor"] == 4
    for row in routed:
        assert row["using_gallery_genuine"] == 2 and row["using_gallery_impostor"] == 4
        assert row["accepted_genuine"] == row["matched_true_accepts"] == 4
        assert row["accepted_impostor"] == 2 and row["matched_false_accepts"] == 4


def test_discovery_audit_detects_changed_count(tmp_path):
    path = tmp_path / "discovery.csv"
    rows = [
        {"panel": "all", "pool": pool, "method": name, "accepted_impostor": 10}
        for pool in POOLS
        for name in METHODS
    ]
    path.write_text(
        "pool,method,routed,accepted_impostor\n"
        + "".join(
            f"{row['pool']},{row['method']},{row['method'] != 'cosine'},10\n"
            for row in rows
            if row["method"] != "h3_static"
        ),
        encoding="utf-8",
    )
    verify(rows, path)
    rows[1]["accepted_impostor"] += 1
    with pytest.raises(ValueError, match="accepted_impostor"):
        verify(rows, path)
