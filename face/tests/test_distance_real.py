"""Protocol checks independent of any private data or checkpoint."""

import json

import numpy as np
import pytest

from face.studies import distance_real as pilot
from face.studies.distance_mechanism import components
from face.studies.distance_shift import center


def test_centering_uses_the_supplied_offset_and_checks_for_collapsed_rows():
    z = np.array([[1, 2], [4, 6]], dtype=np.float32)
    np.testing.assert_allclose(center(z, [1, 1]), [[0, 1], [3 / np.sqrt(34), 5 / np.sqrt(34)]])
    with pytest.raises(ValueError, match="zero vector"):
        center(z, [1, 2])


def test_same_short_distances_and_expected_controls():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(16, 8))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    scores = pilot.all_scores(z[:5], z[5:], k=4)
    assert len(scores) == 54
    assert all(v.shape == (5, 5) and np.isfinite(v).all() for v in scores.values())
    assert {"dd2_a0", "ref16_a1", "cross_a05", "h2_sym", "angular_a0"} <= scores.keys()
    assert "dd32_a0" not in scores


def test_integer_weights_do_not_change_reference_powers():
    w = np.array([[2, 1, 0], [1, 0, 1]])
    g = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
    a = components(w, g)
    b = components(w.astype(float), g.astype(float))
    for key in a:
        np.testing.assert_allclose(a[key], b[key])


@pytest.mark.parametrize(
    "key,error",
    [
        ("source_sha256", "private source"),
        ("checkpoint_sha256", "encoder"),
        ("sampling_seed", "sample protocol"),
        ("unique_images", "sample protocol"),
    ],
)
def test_reject_wrong_cache_provenance_before_scoring(tmp_path, key, error):
    meta = {
        "source_sha256": pilot.SOURCE_SHA256,
        "checkpoint_sha256": pilot.CHECKPOINT_SHA256,
        "sampling_seed": 7301,
        "unique_images": 64000,
        "sampled_ids": 3200,
        "views_per_id": 20,
        key: None,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=error):
        pilot.data(tmp_path)


def test_complementary_galleries_required_for_swaps():
    with pytest.raises(ValueError, match="both complementary"):
        pilot.evaluate(None, {}, pools=("covered", "opposite"))
