"""Detector replay checks using synthetic FEI metadata arrays."""

import hashlib

import numpy as np
import pytest

from face.studies.pose_fei_local import verify_geometry


def test_replay_rejects_a_one_bit_change_even_if_values_compare_equal():
    original = np.zeros((200, 14, 2), dtype=np.float32)
    digest = hashlib.sha256(original).hexdigest()
    replayed = original.copy()
    verify_geometry(replayed, original, digest)
    replayed[0, 0, 1] = -0.0
    assert np.array_equal(replayed, original)
    with pytest.raises(ValueError, match="replay"):
        verify_geometry(replayed, original, digest)
    with pytest.raises(ValueError, match="replay"):
        verify_geometry(original, replayed, digest)
