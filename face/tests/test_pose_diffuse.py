"""Dense synthetic references for the validation-only MUCT graph pilot."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_diffuse, pose_shared


def _panel(n):
    x = np.random.default_rng(7453).normal(size=(n, 2, 5, 16))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _scatter(rows):
    a = np.vstack(rows)
    return a.T @ a / np.sum(a**2)


def _reference(fit):
    x = fit.reshape(len(fit), 10, -1)
    w = _scatter(x - x.mean(axis=1, keepdims=True))
    yield "wccn", w
    yield "total", _scatter(x - x.mean(axis=(0, 1)))
    rng = np.random.default_rng(881)
    orders = [rng.permutation(10) for _ in x]
    for suffix in ("", "_shuffle"):
        neighbors, differences = [], []
        for owner, order in zip(x, orders, strict=True):
            scores = np.exp(owner @ owner.T / 0.07)
            np.fill_diagonal(scores, 0)
            p = scores / scores.sum(axis=1, keepdims=True)
            # Keep P fixed and move the image vectors for the placebo.
            rows = owner[np.argsort(order)] if suffix else owner
            local = p @ rows
            neighbors.append(local - local.mean(axis=0))
            differences.append(rows - local)
        yield "graph" + suffix, (2 * w + _scatter(neighbors)) / 3
        yield "residual" + suffix, (2 * w + _scatter(differences)) / 3


def test_each_whitened_kernel_matches_dense_inverse():
    fit, val = np.split(_panel(19), [13])
    grid = (0.1, 100, 1000)
    expected = dict(_reference(fit))
    x = (val - fit.mean(axis=(0, 1, 2))).reshape(-1, 16)
    outputs = list(pose_diffuse._variants(fit, val, grid))
    assert len(outputs) == len(grid) * 6
    for name, a, z in outputs:
        assert z.shape == val.shape
        covariance = expected[name]
        assert np.trace(covariance) == pytest.approx(1)
        gram = x @ np.linalg.inv(np.eye(16) + 16 * a * covariance) @ x.T
        norm = np.sqrt(gram.diagonal())
        rows = z.reshape(-1, 16)
        np.testing.assert_allclose(
            rows @ rows.T, gram / np.outer(norm, norm), atol=1e-12
        )


def test_poisoned_external_split_and_matching_wccn(monkeypatch):
    x = _panel(276)
    external = camera_scores.split(np.arange(len(x)))[1]
    x[external] = np.nan
    fit, validation = pose_shared._development(x)
    z = next(
        z
        for name, a, z in pose_shared._variants(fit, validation)
        if name == "wccn" and a == 10
    )
    evaluate = camera_scores.evaluate
    _, reference = evaluate(z, z, reps=0)

    def check(left, right, reps):
        assert left is right and len(left) == 69 and reps == 0
        return evaluate(left, right, reps=reps)

    monkeypatch.setattr(camera_scores, "evaluate", check)
    rows = list(pose_diffuse._screen(x, 42, (10,)))
    assert len(rows) == 6
    (actual,) = (row for row in rows if row["method"] == "wccn")
    for k in camera_scores.STRATA:
        assert actual[f"log_tar_{k}"] == reference[k]["log_tar"][0]


def test_strength_selection_uses_mean_pooled_area_and_breaks_ties():
    rows = [
        {
            "seed": seed,
            "method": method,
            "strength": a,
            "log_tar_same": 1,
            "log_tar_cross": 1,
            "log_tar_all": score,
        }
        for seed in range(42, 46)
        for method, a, score in (
            ("graph", 100, 0.8 if seed < 44 else 0.2),
            ("graph", 10, 0.5),
            ("wccn", 10, 0.5),
            ("wccn", 100, 0.7),
        )
    ]
    graph, wccn = pose_diffuse._best(pose_shared._means(rows))
    assert graph["strength"] == 10 and wccn["strength"] == 100
    assert graph["seed"] == wccn["seed"] == "mean"
