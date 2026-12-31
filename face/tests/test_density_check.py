import numpy as np

from face.studies.density_check import audit, near_boundary, scores, summarize


def test_low_density_is_independent_of_the_anchor():
    rng = np.random.default_rng(103)
    z = rng.normal(size=(60, 8))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    query, reference = z[:10], z[10:]
    expected = -np.sort(query @ reference.T, axis=1)[:, -30:].mean(axis=1)
    observed = scores(query, reference)["low_density"]
    np.testing.assert_allclose(observed, np.broadcast_to(expected, observed.shape))


def test_boundary_nearest_and_wider_challenge_are_different():
    labels = np.array([0, 0, 1, 1, 1])
    direct = np.eye(5)
    direct[0, 1:] = [0.4, 0.401, 0.392, 0.35]
    direct[1, [0, 2]] = [0.399, 0.4]
    nearest = np.array([[0, 1], [1, 0], [2, 2]])
    subsets = dict(near_boundary(direct, labels, nearest, 0.4))
    np.testing.assert_array_equal(subsets["window"], nearest)
    np.testing.assert_array_equal(subsets["straddle"], nearest[:, 1:])
    np.testing.assert_array_equal(subsets["wide_straddle"], [[0, 1], [1, 0], [3, 2]])


def test_counts_are_strict_and_empty_panels_have_no_vote():
    scores = {
        "cosine": np.eye(4),
        "low_density": np.broadcast_to([0, 1, 2, 3], (4, 4)),
        "h3": np.broadcast_to([0, 2, 1, 2], (4, 4)),
    }
    triples = np.array([[0, 0, 0], [1, 2, 1], [2, 1, 3]])
    observed = dict(audit(scores, triples))["h3"]
    empty = dict(audit(scores, triples[:, :0]))["h3"]
    assert observed["fixes_density"] == observed["loses_density"] == 1
    assert observed["ties"] == 1
    rows = list(summarize({("covered", "straddle", "h3"): [observed, empty]}))
    assert rows[0]["nonempty"] == 1
    assert rows[0]["panel_mean"] == rows[0]["pooled"] == 0.5
