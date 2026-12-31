"""Counterfactual reference repetition without changing the endpoint cohort."""

import numpy as np
import pytest

from face.studies import distance_redundancy as study
from face.studies.routing import support


def test_collapse_keeps_first_order_without_using_people():
    z = np.array([[2, 0], [1, 1], [2, 0], [0, 1], [1, 1]], np.float64)
    np.testing.assert_array_equal(study.collapse(z), z[[0, 1, 3]])


def test_near_copies_have_exact_cosine_and_are_not_removed():
    ref = np.eye(16).reshape(2, 8, 16)
    four = ref[:, ::2]
    copies = study.near_copies(four)
    np.testing.assert_array_equal(copies, study.near_copies(four))
    np.testing.assert_allclose((four * copies).sum(-1), 0.999)
    np.testing.assert_allclose(np.linalg.norm(copies, axis=-1), 1)
    gallery = study.galleries(ref, copies)
    np.testing.assert_array_equal(gallery["four"], four.reshape(-1, 16))
    np.testing.assert_array_equal(gallery["two_blocks"], ref[:, :4].reshape(-1, 16))
    np.testing.assert_array_equal(gallery["dedup"], gallery["four"])
    assert len(study.collapse(gallery["near"])) == 16
    assert len(study.collapse(gallery["twice"])) == 8
    with pytest.raises(ValueError, match="pre-existing"):
        study.galleries(np.ones_like(ref), copies)


def test_repeated_best_neighbor_opens_second_neighbor_gate():
    ref = np.eye(4)
    q = ref[:1]
    assert support(q, ref)[0] < study.GATE
    assert support(q, np.repeat(ref, 2, axis=0))[0] >= study.GATE


def test_isolated_changes_and_dedup_match_their_controls():
    z = np.random.default_rng(321).standard_normal((8, 8, 128))
    ref = z / np.linalg.norm(z, axis=2, keepdims=True)
    q = ref[:, :1].repeat(2, axis=1).reshape(-1, 128)
    labels = np.repeat(np.arange(8), 2)
    rows = study.evaluate(
        q, ref, study.near_copies(ref[:, ::2]), labels, dict.fromkeys(study.METHODS, 0.5)
    )
    assert rows["dedup"] == rows["four"]
    assert all(tuple(r["method"] for r in table) == study.METHODS for table in rows.values())
    for variant, count in (("four", 0), ("twice_score", 0), ("twice_gate", 16), ("twice", 16)):
        for row in rows[variant]:
            assert row["passes"] == count
            assert row["genuine"] == 16 and row["impostor"] == 224
    assert rows["twice_score"] == rows["four"]
    assert len({group[0]["accepted_genuine"] for group in rows.values()}) == 1
