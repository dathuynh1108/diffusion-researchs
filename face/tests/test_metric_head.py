"""Replay the locked geometry with explicit per-owner operations on toy vectors."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import metric_head


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_directed_edges_contribute_both_endpoint_differences():
    x = np.array([[[0, 0], [1, 0], [0, 2]]], dtype=float)
    p = np.array([[[0, 0.75, 0.25], [1, 0, 0], [0.5, 0.5, 0]]])
    # Unordered edges 01, 02 and 12 have weights 1.75, 0.75 and 0.5.
    expected = np.array([[2.25, -1], [-1, 5]])
    assert_array_equal(metric_head._edge_scatter(x, p), expected)
    assert_array_equal(metric_head._edge_scatter(x + [2, -3], p), expected)


def test_shuffle_uses_one_shared_row_and_column_permutation_per_owner():
    p = np.arange(1, 33, dtype=float).reshape(2, 4, 4)
    p[:, np.arange(4), np.arange(4)] = 0
    p /= p.sum(axis=-1, keepdims=True)
    original = p.copy()
    shuffled = metric_head._shuffle(p, np.random.default_rng(881))
    for i, order in enumerate(([3, 0, 1, 2], [1, 2, 0, 3])):
        permutation = np.eye(4)[order]
        assert_array_equal(shuffled[i], permutation @ original[i] @ permutation.T)
    assert_array_equal(p, original)


def _transition(similarity):
    weights = np.exp(similarity / 0.07)
    np.fill_diagonal(weights, 0)
    return weights / weights.sum(axis=1, keepdims=True)


def _reference(groups, width):
    """Construct M = V (I + 0.1 d V' S V)^(-1) V' using SVD and dense inverses."""
    owners = [_unit(x.astype(float)) for group in groups for x in group]
    all_rows = np.vstack(owners)
    d = all_rows.shape[1]
    center = all_rows.mean(axis=0)
    _, _, vt = np.linalg.svd(all_rows - center, full_matrices=False)
    axes = vt[:width].T
    names = ["wccn", "local", "near", "far", "shuffle"]
    if all(len(x) == 32 for x in owners):
        names.append("block")
    scatter = {key: np.zeros((d, d)) for key in names}
    rng = np.random.default_rng(881)
    for x in owners:
        n = len(x)
        h = np.eye(n) - np.ones((n, n)) / n
        p = _transition(x @ x.T)
        q = np.eye(n)[rng.permutation(n)]
        for key, y in (
            ("wccn", h @ x),
            ("local", h @ p @ x),
            ("shuffle", h @ q @ p @ q.T @ x),
        ):
            scatter[key] += y.T @ y
        # Explicitly retain every directed difference, including reverse edges.
        edges = x[:, None, :] - x[None, :, :]
        for key, weights in (("near", p), ("far", _transition(-(x @ x.T)))):
            scatter[key] += np.einsum("ij,ijd,ije->de", weights, edges, edges)
        if "block" in scatter:
            means = np.stack([x[i::4].mean(axis=0) for i in range(4)])
            means -= means.mean(axis=0)
            scatter["block"] += means.T @ means

    normalized = {k: s / np.trace(s) for k, s in scatter.items()}
    metrics = {"pca": axes @ axes.T}
    for name, s in normalized.items():
        if name not in ("wccn", "local"):
            s = (2 * normalized["wccn"] + s) / 3
        metrics[name] = (
            axes @ np.linalg.inv(np.eye(width) + 0.1 * d * axes.T @ s @ axes) @ axes.T
        )
    graph = (2 * normalized["wccn"] + normalized["local"]) / 3
    metrics["graph"] = (
        axes @ np.linalg.inv(np.eye(width) + 0.1 * d * axes.T @ graph @ axes) @ axes.T
    )
    metrics["full"] = np.linalg.inv(np.eye(d) + 0.1 * d * graph)
    return center, metrics


@pytest.mark.parametrize("layout", [((4, 32),), ((65, 3), (3, 4))])
def test_projection_replays_inverse_metric_and_saved_cosines(tmp_path, layout):
    # The mixed layout also crosses the 64-owner processing boundary.
    rng = np.random.default_rng(938)
    d, width = 9, 4
    groups = [
        _unit(rng.normal(size=(count, views, d)) + 0.25).astype(np.float32)
        for count, views in layout
    ]
    center, metrics = _reference(groups, width)
    heads = metric_head.fit(groups, width)
    assert set(heads) == set(metrics)
    probes = rng.normal(size=(7, d)).astype(np.float32)
    centered = _unit(probes.astype(float)) - center
    for name, head in heads.items():
        assert isinstance(head, CompactHead)
        assert head.matrix.shape == (d, d if name == "full" else width)
        assert_array_equal(head.offset, center.astype(np.float32))
        # Axis signs and orthogonal changes of basis leave this form invariant.
        w = head.matrix.astype(float)
        assert_allclose(w @ w.T, metrics[name], rtol=0, atol=2e-7, err_msg=name)
        gram = centered @ metrics[name] @ centered.T
        norms = np.sqrt(gram.diagonal())
        expected = gram / np.outer(norms, norms)
        path = tmp_path / f"{name}.npz"
        head.save(path)
        replay = CompactHead.load(path)
        actual = replay.encode(probes)
        assert actual.dtype == np.float32
        assert_array_equal(actual, head.encode(probes))
        assert_allclose(actual @ actual.T, expected, rtol=0, atol=1e-6, err_msg=name)


def test_reject_insufficient_views_or_invalid_fitting_data():
    groups = [_unit(np.random.default_rng(7).normal(size=(2, 4, 7)))]
    with pytest.raises(ValueError, match="three views"):
        metric_head.fit([groups[0][:, :2]], 3)
    with pytest.raises(ValueError, match="unit"):
        metric_head.fit([2 * groups[0]], 3)
    with pytest.raises(ValueError, match="output dimension"):
        metric_head.fit(groups, 8)
    with pytest.raises(ValueError, match="variation"):
        metric_head.fit([np.broadcast_to(np.eye(7)[0], (2, 4, 7))], 3)
