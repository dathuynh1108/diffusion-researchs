"""Synthetic link supervision with no identities at scoring time."""

import json

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.cfp import unit
from face.reviews.teacher_study.analysis.link_teacher import fit, predict
from numpy.testing import assert_allclose


def _batches():
    rng = np.random.default_rng(721)
    centers = rng.normal(size=(12, 24))
    out = []
    for k in (4, 8):
        i = np.arange(12).repeat(3)
        j = np.arange(k).repeat(3)
        x = centers[i] + 0.35 * rng.normal(size=(len(i), 24))
        refs = centers[j] + 0.35 * rng.normal(size=(len(j), 24))
        out.append((x, refs, i[:, None] == j))
    return out


def test_json_inference_and_permutation():
    batches = _batches()
    model = json.loads(json.dumps(fit(batches), allow_nan=False))
    x, refs, target = batches[0]
    p = predict(model, x, refs)
    assert p.dtype == np.float64 and p.shape == (len(x), len(refs) + 1)
    assert_allclose(p.sum(1), 1)
    assert (p >= 0).all()
    assert p[target.any(1), -1].mean() < 0.2
    assert p[~target.any(1), -1].mean() > 0.8
    order = np.random.default_rng(333).permutation(len(refs))
    assert_allclose(predict(model, x[::3], refs[order]), p[::3, np.r_[order, -1]])


def test_fitted_gradient_matches_dense_uniform_target_cross_entropy():
    # Independently construct the full design and soft labels on unequal banks.
    batches = _batches()
    model = fit(batches)
    gradients, features, weights = [], [], []
    for x, refs, y in batches:
        s = unit(x) @ unit(refs).T
        top = np.sort(s, axis=1)[:, -2:]
        a = np.stack(np.broadcast_arrays(s, top[:, 1:2], top[:, 0:1]), axis=-1).reshape(
            -1, 3
        )
        truth = y / np.maximum(y.sum(1, keepdims=True), 1)
        delta = (predict(model, x, refs)[:, :-1] - truth).ravel()
        gradients.append(np.r_[delta.sum(), delta @ a])
        features.append(a)
        weights.append(np.full(len(a), 1 / len(refs)))
    w = np.concatenate(weights)
    a = np.vstack(features)
    center = np.average(a, axis=0, weights=w)
    variance = np.average((a - center) ** 2, axis=0, weights=w)
    slopes = [model[key] for key in ("cosine", "best", "second")]
    gradient = np.sum(gradients, axis=0) / w.sum()
    gradient[1:] += 0.01 * variance * slopes
    assert_allclose(gradient, 0, atol=2e-6)


def test_uninformative_photos_preserve_null_odds_and_ties():
    model = fit(_batches())
    x, refs, _ = _batches()[0]
    one = predict(model, x, refs[:1])
    many = predict(model, x, np.repeat(refs[:1], 37, axis=0))
    assert_allclose(many[:, -1], one[:, -1], atol=1e-14)
    assert_allclose(many[:, :-1], np.repeat(one[:, :1] / 37, 37, axis=1))


@pytest.mark.parametrize("present", [False, True])
def test_single_class_and_invalid_inputs(present):
    x, r = np.ones((5, 2)), np.ones((1, 2))
    target = np.full((len(x), len(r)), present)
    model = fit([(x, r, target)])
    p = predict(model, x, r)
    assert_allclose(p[:, -1], float(not present), atol=1e-5)
    with pytest.raises(ValueError):
        fit([(x, r, target.T)])
    with pytest.raises(ValueError):
        fit([])
    with pytest.raises(ValueError):
        predict(model, x, r[:0])
