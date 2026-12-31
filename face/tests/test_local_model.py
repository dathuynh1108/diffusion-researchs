"""Independent synthetic checks for two-shot regression and panel separation."""

import numpy as np
import pytest

from face.studies import local_model as lm


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def design(offset):
    t = np.clip(offset / 0.30, -7 / 3, 7 / 3)
    return np.stack((t, abs(t)), axis=-1)


def ridge(z, h, prior, penalty):
    """Solve the augmented least-squares system with a free intercept."""
    reg = np.sqrt(2 * penalty)
    rows = np.vstack((np.column_stack((np.ones(2), h)), reg * np.eye(3)[1:]))
    return np.linalg.lstsq(rows, np.vstack((z, reg * prior)), rcond=None)[0]


def test_eligibility_and_selection_respect_threshold_and_distinct_offsets():
    a = [[0.49, -2], [0.5, -0.4], [0.8, 0.3], [0.9, 0.05], [0.9, 0.6]]
    b = [[0.1, 3], [0.5, -0.2], [0.6, 0.07], [0.8, -0.7], [0.4, -1]]
    g = np.tile(np.array([a, b]), (5, 1, 1, 1))
    g[1, 0, 1:, 1] = 0.2  # Only one distinct valid offset
    g[2, 0, 2:, 0] = 0.49
    g[3, 1, :, 0] = 0.49
    g[4, 0, 1, 0] = 0.49  # A contains positive offsets only
    g[4, 1, 2:, 0] = 0.49
    np.testing.assert_array_equal(lm.eligible(g), [True, False, False, False, True])
    assert {k: v[0].tolist() for k, v in lm.enroll(g[:1, 0]).items()} == {
        "random": [1, 2],
        "span": [1, 4],
        "frontal": [3, 2],
        "confidence": [3, 4],
        "extent": [3, 4],
    }
    for key, idx in (("first", 1), ("turned", 3), ("front", 2)):
        np.testing.assert_array_equal(lm.query(g[:1, 1], key), [idx])
    with pytest.raises(ValueError, match="Missing enrollment"):
        lm.enroll(g[:, 0])
    with pytest.raises(ValueError, match="Missing probe"):
        lm.query(g[:, 1], "first")


def inputs():
    rng = np.random.default_rng(821)
    x = rng.normal(size=(5, 2, 8, 11))
    g = np.empty((5, 2, 8, 2))
    g[..., 0] = 0.75
    g[..., 1] = np.linspace(-0.4, 0.4, 8)
    g[:, 0, :, 1] += np.array([0, 0.01, 0.22, -0.19, 0.35])[:, None]
    g[:, 0, 4] = [0.4, 2]  # Excluded from both span selection and shared fit
    g[:, 1, 3, 1] = [-0.8, 0.6, 0.5, -0.55, 0.9]
    return x, g


def test_shared_fit_matches_person_intercepts_and_ignores_probes():
    x, g = inputs()
    panel = lm.prepare(x, g)
    rows, views = np.where(g[:, 0, :, 0] >= 0.5)
    a = np.column_stack((np.eye(len(x))[rows], design(g[rows, 0, views, 1])))
    a = np.vstack((a, 1e-4 * np.eye(a.shape[1])[-2:]))
    y = np.vstack((normalize(x[rows, 0, views]), np.zeros((2, x.shape[-1]))))
    expected = np.linalg.lstsq(a, y, rcond=None)[0][-2:]
    np.testing.assert_allclose(lm.shared_response(panel), expected, atol=1e-13)

    x[:, 1] *= -1
    g[:, 1, :, 1] *= -1
    changed = lm.prepare(x, g, "front")
    np.testing.assert_array_equal(panel.gallery, changed.gallery)
    np.testing.assert_array_equal(panel.geometry, changed.geometry)
    np.testing.assert_array_equal(lm.shared_response(panel), lm.shared_response(changed))
    x[:, 0] *= -1
    g[:, 0, :, 1] *= -1
    again = lm.prepare(x, g, "front")
    np.testing.assert_array_equal(changed.probe, again.probe)
    np.testing.assert_array_equal(changed.pose, again.pose)


@pytest.mark.parametrize("penalty", [0.03, 4.0])
def test_two_shot_weights_match_independent_ridge_and_cosine(penalty):
    rng = np.random.default_rng(632)
    z = normalize(rng.normal(size=(4, 2, 12)))
    q = normalize(rng.normal(size=(259, 12)))  # Cross a chunk boundary
    h = design(np.array([[-0.3, 0.55], [0.1, 0.2], [-1, -0.8], [-0.1, 0.1]]))
    t = design(rng.uniform(-1, 1, len(q)))
    target = np.column_stack((np.ones(len(q)), t))
    coefs = np.stack([ridge(np.eye(2), a, np.zeros((2, 2)), penalty) for a in h])
    expected = target @ coefs[:, :, 1].T
    w = lm.weight(z, h, t, penalty)
    np.testing.assert_allclose(w, expected, atol=1e-13)
    if penalty < 1:
        assert (w < 0).any() and (w > 1).any()
    for prior in (None, rng.normal(size=(2, z.shape[-1]))):
        base = np.zeros((2, z.shape[-1])) if prior is None else prior
        fit = np.stack([ridge(u, v, base, penalty) for u, v in zip(z, h, strict=True)])
        slopes = lm.fit_pair(z, h, prior, penalty) + base
        np.testing.assert_allclose(slopes, fit[:, 1:], atol=1e-13)
        pred = normalize(np.einsum("qi,gid->qgd", target, fit))
        cosine = np.einsum("qd,qgd->qg", q, pred)
        scores = lm.predict(z.mean(1), h.mean(1), slopes, (q, t), block=13)
        np.testing.assert_allclose(scores, cosine, atol=1e-13)
        if prior is None:
            np.testing.assert_allclose(lm.score_mix(z, q, w, "cpu"), cosine, atol=1e-13)


def test_donor_and_reverse_change_only_the_intended_term():
    x, g = inputs()
    panel = lm.prepare(x, g)
    prior = np.random.default_rng(55).normal(size=(2, x.shape[-1])) / 10
    z = normalize(x[:, 0, [0, 7]])
    h = design(g[:, 0, [0, 7], 1])
    q, t = normalize(x[:, 1, 3]), design(g[:, 1, 3, 1])
    fitted = np.stack([ridge(u, v, prior, 4) for u, v in zip(z, h, strict=True)])[:, 1:]
    # Closest pair in enrollment geometry, then a three-cycle.
    permutation = [1, 0, 4, 2, 3]
    audit = {}
    scores = dict(lm.responses(panel, prior, audit))
    assert audit["equivalence_error"] < 1e-13
    for name, slopes, features in (
        ("personal", fitted, t),
        ("shared", np.tile(prior, (len(z), 1, 1)), t),
        ("donor", fitted[permutation], t),
        ("reverse", fitted, t * [-1, 1]),
    ):
        delta = features[:, None] - h.mean(1)
        pred = normalize(z.mean(1) + np.einsum("qgi,gid->qgd", delta, slopes))
        np.testing.assert_allclose(scores[name], np.einsum("qd,qgd->qg", q, pred), atol=1e-13)
    order = [2, 1, 4, 0, 3]
    x[:, 1], g[:, 1] = x[order, 1], g[order, 1]
    shuffled = dict(lm.responses(lm.prepare(x, g), prior, {}))
    for key, score in scores.items():
        np.testing.assert_allclose(shuffled[key], score[order], atol=1e-13)
