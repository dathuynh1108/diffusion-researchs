"""Numerical and artifact checks for the compact verification experiment."""

import numpy as np
import pytest
import torch

from face.studies import metric_head, metric_mechanism, metric_study, metric_support
from face.studies.metric_export import Verifier


def _unit(seed=39, views=8):
    x = np.random.default_rng(seed).normal(size=(16, views, 12))
    return (x / np.linalg.norm(x, axis=2, keepdims=True)).astype(np.float32)


def test_spectrum_control_preserves_singular_values_and_wccn_axes():
    heads = metric_head.fit([_unit()], width=7)
    graph, wccn = heads["graph"], heads["wccn"]
    control = metric_mechanism.align_spectrum(graph, wccn)
    u, _, _ = np.linalg.svd(wccn.matrix, full_matrices=False)
    values = np.linalg.svd(graph.matrix, compute_uv=False)
    m = control.matrix @ control.matrix.T
    np.testing.assert_allclose(u.T @ m @ u, np.diag(values**2), atol=1e-6)
    assert not np.allclose(m, graph.matrix @ graph.matrix.T)


def test_restricting_to_all_views_matches_full_graph():
    x = _unit()
    heads = metric_head.fit([x], width=7)
    full = metric_mechanism.restricted(x, heads["pca"], size=8)
    small = metric_mechanism.restricted(x, heads["pca"], size=4)
    np.testing.assert_allclose(full.matrix, heads["graph"].matrix, atol=2e-7)
    assert not np.allclose(small.matrix, full.matrix)
    with pytest.raises(ValueError):
        metric_mechanism.restricted(x, heads["pca"], size=3)


def test_cfp_neighborhood_keeps_same_pca_subspace():
    heads = metric_support.models(_unit(views=14), width=7)
    v = heads["pca"].matrix
    for k in ("graph", "restricted", "shuffle"):
        y = heads[k].matrix
        np.testing.assert_allclose(v @ v.T @ y, y, atol=2e-7)


def test_script_and_numpy_agree_for_one_image_and_batches(tmp_path):
    x = _unit()
    head = metric_head.fit([x], width=7)["graph"]
    verifier = Verifier(torch.nn.Identity(), head).eval()
    path = tmp_path / "metric.pt"
    torch.jit.save(torch.jit.script(verifier), str(path))
    model = torch.jit.load(str(path))
    for batch in (x[0, :1], x[0]):
        np.testing.assert_allclose(
            model(torch.tensor(batch)), head.encode(batch), atol=3e-7
        )


def test_archive_enforces_counts_and_order(tmp_path):
    for counts in ((5, 4), (4, 5)):
        path = tmp_path / f"{counts[0]}.npz"
        x = np.zeros((9, 10, 512), dtype=np.float32)
        x[:, :, 0] = 1
        np.savez(path, val=x[: counts[0]], test=x[counts[0] :])
        if counts[0] == 5:
            v, t = metric_study._load(path, (5, 4, 10))
            assert len(v) == 5 and len(t) == 4
        else:
            with pytest.raises(ValueError, match="layout"):
                metric_study._load(path, (5, 4, 10))
