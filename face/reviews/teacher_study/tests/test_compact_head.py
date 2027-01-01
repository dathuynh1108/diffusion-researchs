"""Synthetic inputs only. Exercise the deployable head without a training stack."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead


def test_encoding_is_per_vector_in_float32_and_centers_after_normalizing():
    matrix = np.array([[1.0, 2.0], [0.0, -3.0], [2.0, 1.0]])
    offset = np.array([0.1, -0.2, 0.3])
    x = np.array([[[3, 4, 0], [0, 2, -1]], [[5, 0, 1], [2, -1, 3]]])
    expected = (x / np.linalg.norm(x, axis=-1, keepdims=True) - offset) @ matrix
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    head = CompactHead(matrix, offset)
    matrix.fill(0)
    offset.fill(0)
    result = head.encode(x)
    assert result.shape == (2, 2, 2)
    assert result.dtype == head.matrix.dtype == head.offset.dtype == np.float32
    assert_allclose(result, expected, atol=2e-7)
    assert_allclose(head.encode(x[1, 0]), result[1, 0], atol=2e-7)
    assert_allclose(head.encode(5 * x), result, atol=2e-7)


def test_square_one_dimension_and_extreme_input_scales():
    head = CompactHead(np.eye(2), [0, 0])
    assert_allclose(head.encode([[3e-30, 4e-30], [3e30, 4e30]]), [[0.6, 0.8]] * 2)
    assert_array_equal(CompactHead([[2]], [0]).encode([-3]), [-1])


@pytest.mark.parametrize(
    "weights,bias",
    [
        (np.ones(2), [0, 0]),
        (np.ones((1, 2)), [0]),
        (np.ones((2, 0)), [0, 0]),
        (np.zeros((2, 1)), [0, 0]),
        (np.eye(2), [[0, 0]]),
        (np.eye(2), [0]),
        (np.eye(2), [0, np.nan]),
        ([[np.inf]], [0]),
        ([[1e100]], [0]),
        ([[1j]], [0]),
        ([["2"]], [0]),
    ],
)
def test_reject_bad_parameters(weights, bias):
    with pytest.raises(ValueError):
        CompactHead(weights, bias)


@pytest.mark.parametrize(
    "x",
    [0, [], [0, 0], [1], [1, np.inf], [np.nan, 2], [1j, 0], [[1, 0], [0, 0]]],
)
def test_reject_bad_vector_or_batch(x):
    with pytest.raises(ValueError):
        CompactHead(np.eye(2), [0, 0]).encode(x)


def test_reject_zero_after_centering_or_projection():
    with pytest.raises(ValueError):
        CompactHead(np.eye(2), [1, 0]).encode([4, 0])
    with pytest.raises(ValueError):
        CompactHead([[1], [0]], [0, 0]).encode([[1, 0], [0, 1]])


def test_exclusive_round_trip_with_no_implicit_extension(tmp_path):
    path = tmp_path / "head"
    head = CompactHead([[2], [-1]], [0.25, 0])
    head.save(path)
    saved = path.read_bytes()
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == ["matrix", "offset"]
        for field in data.files:
            assert data[field].dtype == np.float32
            assert_array_equal(data[field], getattr(head, field))
    restored = CompactHead.load(path)
    assert_array_equal(restored.encode([1, 2]), head.encode([1, 2]))
    with pytest.raises(FileExistsError):
        CompactHead(np.eye(2), [0, 0]).save(path)
    assert path.read_bytes() == saved


@pytest.mark.parametrize(
    "problem", ["missing", "extra", "pickle", "dtype", "shape", "nan", "npy"]
)
def test_reject_nonconforming_archive(tmp_path, problem):
    path = tmp_path / "test.npz"
    arrays = {"matrix": np.eye(2, dtype=np.float32), "offset": np.zeros(2, np.float32)}
    if problem == "missing":
        del arrays["offset"]
    elif problem == "extra":
        arrays["other"] = np.zeros(1)
    elif problem == "pickle":
        arrays["offset"] = np.array([0, 1], dtype=object)
    elif problem == "dtype":
        arrays["matrix"] = arrays["matrix"].astype(np.float64)
    elif problem == "shape":
        arrays["offset"] = arrays["offset"][:, None]
    elif problem == "nan":
        arrays["matrix"][0, 1] = np.nan
    with path.open("xb") as stream:
        if problem == "npy":
            np.save(stream, arrays["matrix"])
        else:
            np.savez(stream, **arrays)
    with pytest.raises(ValueError):
        CompactHead.load(path)
