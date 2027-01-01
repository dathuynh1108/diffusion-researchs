"""Synthetic paired blocks, with owners split across files."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from face.reviews.teacher_study.analysis import single_data


def _write(root, second_slot=1):
    folder = root / "paired"
    folder.mkdir()
    counts = [2, 1, 4, 3, 2, 1]
    labels = np.repeat([12, 2**54 + 1, 7, 16, 10, 2**54], counts)
    slots = np.concatenate([np.arange(n) for n in counts])
    slots[1] = second_slot
    axes = np.eye(len(labels), 512, dtype=np.float32)
    for i, dtype in enumerate((np.uint64, np.int64)):
        rows = np.arange(len(labels))[i::2][::-1]
        np.savez(
            folder / f"block-{i:04d}.npz",
            labels=labels[rows].astype(dtype),
            slots=slots[rows],
            cnn=3 * axes[rows],
            vit=-5 * axes[rows],
            ignored=np.array([None], dtype=object),
        )
    return axes


def test_training_preserves_all_slots_in_label_order(tmp_path, monkeypatch):
    axes = _write(tmp_path)
    monkeypatch.setattr(single_data, "_EXPECTED_OWNERS", (2, 2, 1, 1))
    panel = single_data.training(tmp_path)
    assert set(panel) == {"cnn", "vit"}
    expected = ([[12], [2]], [[10, 11], [0, 1]], [[7, 8, 9]], [[3, 4, 5, 6]])
    for name, sign in (("cnn", 1), ("vit", -1)):
        assert isinstance(panel[name], list)
        for actual, rows in zip(panel[name], expected, strict=True):
            assert actual.dtype == np.float64
            assert_array_equal(actual, sign * axes[np.asarray(rows)])


def test_training_requires_the_locked_inventory(tmp_path):
    assert single_data._EXPECTED_OWNERS == (4067, 779, 291, 610)
    with pytest.raises(ValueError, match="No paired blocks"):
        single_data.training(tmp_path)
    _write(tmp_path)
    with pytest.raises(ValueError, match="owner counts"):
        single_data.training(tmp_path)


@pytest.mark.parametrize("second_slot", [0, 2])
def test_training_rejects_duplicate_or_missing_slots(tmp_path, second_slot):
    _write(tmp_path, second_slot)
    with pytest.raises(ValueError, match="Duplicate or missing paired slots"):
        single_data.training(tmp_path)
