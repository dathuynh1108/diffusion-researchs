"""Synthetic checks of the MUCT development split and condition-shift metric."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_shared


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _data(n):
    rng = np.random.default_rng(671)
    signal = rng.normal(size=(n, 1, 1, 12))
    condition = rng.normal(size=(1, 2, 5, 12))
    return _unit(signal + condition + rng.normal(size=(n, 2, 5, 12)))


def test_first_split_only_and_validation_roc(monkeypatch):
    panel = _data(276)
    order = np.random.default_rng(7842).permutation(len(panel))
    panel[order[138:]] = np.nan
    fit, validation = pose_shared._development(panel)
    np.testing.assert_array_equal(fit, panel[order[:69]])
    np.testing.assert_array_equal(validation, panel[order[69:138]])
    evaluate = camera_scores.evaluate

    def check(x, y, reps):
        assert x is y and reps == 0 and len(x) == 69
        return evaluate(x, y, reps=reps)

    monkeypatch.setattr(camera_scores, "evaluate", check)
    rows = list(pose_shared._screen(panel, "a0", 42))
    assert len(rows) == 15
    assert [r["method"] for r in rows if r["condition_at_inference"]] == [
        "condition_center"
    ]
    _, expected = evaluate(validation, validation, reps=0)
    for k in ("same", "cross", "all"):
        assert rows[0][f"log_tar_{k}"] == expected[k]["log_tar"][0]


def test_exact_full_width_metrics_and_single_image_inference():
    x = _data(27)
    fit, check = x[:19], x[19:]
    methods = {(m, a): z for m, a, z in pose_shared._variants(fit, check)}
    center = fit.mean(axis=(0, 1, 2))
    np.testing.assert_allclose(methods["raw", ""], check)
    np.testing.assert_allclose(methods["center", ""], _unit(check - center))
    np.testing.assert_allclose(
        methods["condition_center", ""], _unit(check - fit.mean(axis=0))
    )
    shared = (fit.mean(axis=0) - center).reshape(10, 12)
    within = (fit - fit.mean(axis=(1, 2), keepdims=True)).reshape(-1, 12)
    rng = np.random.default_rng(7844)
    permutation = np.stack([rng.permutation(10) for _ in range(len(fit))])
    shuffled = fit.reshape(-1, 10, 12)[np.arange(len(fit))[:, None], permutation]
    permuted = shuffled.mean(axis=0) - center
    y = (check - center).reshape(-1, 12)
    for method, residuals in (
        ("shared", shared),
        ("wccn", within),
        ("permuted", permuted),
    ):
        c = residuals.T @ residuals
        for strength in (0.01, 0.1, 1, 10):
            z = methods[method, strength]
            assert z.shape == check.shape
            v = z.reshape(-1, 12)
            # Cosine in the whitened space equals this normalized kernel.
            metric = np.linalg.inv(np.eye(12) + strength * 12 * c / np.trace(c))
            gram = y @ metric @ y.T
            norm = np.sqrt(np.diag(gram))
            expected = gram / np.outer(norm, norm)
            np.testing.assert_allclose(v @ v.T, expected, atol=1e-12)
    # Repeating the same input under every condition cannot affect image-only heads.
    repeated = np.broadcast_to(check[0, 1, 2], (2, 2, 5, 12))
    for method, a, z in pose_shared._variants(fit, repeated):
        if method != "condition_center":
            np.testing.assert_allclose(
                z, np.broadcast_to(methods[method, a][0, 1, 2], z.shape), atol=1e-12
            )


def test_no_grid_selection_within_each_seed():
    rows = [
        {
            "seed": seed,
            "method": "shared",
            "strength": a,
            "log_tar_same": s,
            "log_tar_cross": s,
            "log_tar_all": s,
        }
        for seed in range(42, 46)
        for a, s in [(1, seed / 100), (10, 1 - seed / 100)]
    ]
    first, second = pose_shared._means(rows)
    assert first["log_tar_all"] == pytest.approx(0.435)
    assert second["log_tar_all"] == pytest.approx(0.565)
    with pytest.raises(ValueError, match="Incomplete"):
        list(pose_shared._means(rows[1:]))
