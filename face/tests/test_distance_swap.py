"""Check masked three-start scoring against full physical graphs."""

import numpy as np
import pytest
import torch

from face.studies.connectivity import edges
from face.studies.diffusion_distance import full_scores
from face.studies.distance_swap import score
from face.studies.support_swap import score as original
from face.studies.support_swap import table


def draws():
    rng = np.random.default_rng(974)
    features = rng.normal(size=(26, 19))
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    q, r = features[:9], features[9:]
    triples = np.array([[2, 4, 6], [8, 3, 0], [2, 4, 6]])
    keep = np.ones((3, len(r)), dtype=bool)
    keep[0, [0, 4, 5, 6]] = False
    keep[1, [4, 9]] = False
    keep[2, [0, 4, 8, 9]] = False
    return q, r, triples, keep


def evaluate(q, r, triples, keep, device="cpu", fn=score, **kwargs):
    q, r, triples, keep = (torch.as_tensor(t, device=device) for t in (q, r, triples, keep))
    values = fn(q, r, table(q, r), triples, keep, k=5, **kwargs)
    return {name: value.cpu().numpy() for name, value in values.items()}


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_masked_distance_matches_all_query_walks(device):
    q, r, triples, keep = draws()
    observed = evaluate(q, r, triples, keep, device)
    for row, ((a, p, n), mask) in enumerate(zip(triples, keep, strict=True)):
        w, g, _ = edges(q, r[mask], k=5)
        expected = full_scores(w, g)
        center = w @ r[mask]
        center /= np.linalg.norm(center, axis=1, keepdims=True)
        expected.update(cosine=q @ q.T, centroid=center @ center.T)
        assert len(observed) == 17 and observed.keys() == expected.keys()
        for key, matrix in expected.items():
            np.testing.assert_allclose(
                observed[key][row],
                matrix[a, [p, n]],
                atol=1e-10,
                rtol=1e-10,
                err_msg=key,
            )


def test_alpha_zero_matches_original_reference_paths():
    args = draws()
    prior = evaluate(*args, fn=original)
    observed = evaluate(*args)
    for key, reference in (("h3_a0", "h3"), ("sym_a0", "h3_sym")):
        np.testing.assert_allclose(observed[key], prior[reference], rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_components_match_full_transition_gram_and_preserve_original_scores(device):
    q, r, triples, keep = draws()
    prior = evaluate(q, r, triples, keep, device)
    observed = evaluate(q, r, triples, keep, device, decompose=True)
    assert len(prior) == 17 and len(observed) == 27
    for name, value in prior.items():
        np.testing.assert_array_equal(observed[name], value)
    for row, ((a, p, n), mask) in enumerate(zip(triples, keep, strict=True)):
        w, g, _ = edges(q, r[mask], k=5)
        raw = np.block([[np.zeros((len(q), len(q))), w], [w.T, g]])
        for tag, alpha in (("0", 0), ("05", 0.5), ("1", 1)):
            degrees = raw.sum(1)
            kernel = raw / np.outer(degrees, degrees) ** alpha
            pi = kernel.sum(1) / kernel.sum()
            walk = np.linalg.matrix_power(kernel / kernel.sum(1, keepdims=True), 2)
            if alpha == 0:
                symmetric = np.sqrt(walk * walk.T)
                np.testing.assert_allclose(observed["h2_sym"][row], symmetric[a, [p, n]])
            gram = walk @ np.diag(1 / pi) @ walk.T
            cross = gram[a, [p, n]]
            norm = gram.diagonal()[[p, n]]
            for name, expected in {
                "cross": cross,
                "negative_norm": -norm,
                "angular": cross / np.sqrt(gram[a, a] * norm),
                "dd2": 2 * cross - gram[a, a] - norm,
            }.items():
                np.testing.assert_allclose(
                    observed[f"{name}_a{tag}"][row], expected, atol=1e-10, rtol=1e-10
                )


def test_discarded_reference_ties_do_not_affect_ranking():
    q, r, triples, keep = draws()
    expected = evaluate(q, r, triples, keep)
    q = np.pad(q, ((0, 0), (0, 1)))
    r = np.pad(r, ((0, 0), (0, 1)))
    r[4] = np.eye(r.shape[1])[-1]
    observed = evaluate(q, r, triples, keep)
    for key in expected:
        np.testing.assert_allclose(observed[key], expected[key], atol=1e-11, rtol=1e-11)
    keep[0, 4] = True
    with pytest.raises(ValueError, match="tie"):
        evaluate(q, r, triples, keep)
