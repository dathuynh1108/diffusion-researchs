"""Self-contained paired blocks with synthetic integer IDs and unit axes."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.lfw_panel import load
from numpy.testing import assert_allclose, assert_array_equal


def _arrays():
    counts = [4, 2, 3, 4, 2, 1, 2]
    labels = np.repeat([1002, 7, 81, 2021, 104, 56, 405], counts)
    slots = np.concatenate([np.arange(n) for n in counts])
    z = np.eye(len(labels), 512, dtype=np.float32)
    return {"labels": labels, "slots": slots, "cnn": 3 * z, "vit": -7 * z}


def _write(root, arrays, order=None):
    folder = root / "paired"
    folder.mkdir(exist_ok=True)
    if order is None:
        order = np.arange(len(arrays["labels"]))
    for i in range(2):
        rows = order[i::2]
        np.savez(
            folder / f"block-{i:04d}.npz", **{k: v[rows] for k, v in arrays.items()}
        )


def test_reproducible_balanced_cohorts_and_slot_alignment(tmp_path):
    arrays = _arrays()
    _write(tmp_path, arrays)
    # Files outside paired/block-*.npz must not affect the panel.
    np.savez(tmp_path / "block-0000.npz", ignored=np.arange(3))
    np.savez(tmp_path / "paired" / "extra.npz", ignored=np.arange(3))
    panel = load(tmp_path)
    assert set(panel) == {"cnn", "vit"}
    for cnn, vit, size in zip(panel["cnn"], panel["vit"], (4, 2), strict=True):
        assert cnn.shape == vit.shape == (2, size, 512)
        assert cnn.dtype == vit.dtype == np.float64
        assert_allclose(cnn, -vit)
        assert_allclose(np.linalg.norm(cnn, axis=-1), 1)
        rows = cnn.argmax(axis=-1)
        owners = arrays["labels"][rows]
        assert np.all(owners == owners[:, :1])
        assert len(np.unique(owners)) == 2
        if size == 4:
            assert set(owners[:, 0]) == {1002, 2021}
        else:
            assert set(owners[:, 0]) <= {7, 104, 405}
        assert_array_equal(
            np.sort(arrays["slots"][rows]), np.tile(np.arange(size), (2, 1))
        )

    arrays["cnn"] *= -5
    _write(tmp_path, arrays, np.arange(len(arrays["labels"]))[::-1])
    again = load(tmp_path, seed=17341)
    for i in (0, 1):
        assert_array_equal(again["cnn"][i], -panel["cnn"][i])
        assert_array_equal(again["vit"][i], panel["vit"][i])
    assert not np.array_equal(load(tmp_path, seed=521)["vit"][0], panel["vit"][0])


def test_empty_or_unbalanced(tmp_path):
    with pytest.raises(ValueError, match="No paired blocks"):
        load(tmp_path)
    _write(tmp_path, _arrays(), np.r_[0:4, 9:13])
    with pytest.raises(ValueError, match="donors"):
        load(tmp_path)


@pytest.mark.parametrize("index,value", [(1, 0), (4, 2), (4, -1), (4, 4)])
def test_duplicate_across_blocks_missing_and_invalid_slots(tmp_path, index, value):
    arrays = _arrays()
    arrays["slots"][index] = value
    _write(tmp_path, arrays)
    with pytest.raises(ValueError, match="slot"):
        load(tmp_path)


@pytest.mark.parametrize(
    "key, change",
    [
        ("labels", lambda x: x.astype(float)),
        ("slots", lambda x: x[:, None]),
        ("cnn", lambda x: x[:, :-1]),
        ("vit", lambda x: x.astype(object)),
        ("vit", lambda x: np.full_like(x, np.nan)),
        ("cnn", np.zeros_like),
    ],
)
def test_malformed_arrays(tmp_path, key, change):
    arrays = _arrays()
    arrays[key] = change(arrays[key])
    _write(tmp_path, arrays)
    with pytest.raises(ValueError):
        load(tmp_path)


def test_missing_required_field(tmp_path):
    arrays = _arrays()
    del arrays["vit"]
    _write(tmp_path, arrays)
    with pytest.raises(ValueError, match="Missing"):
        load(tmp_path)
