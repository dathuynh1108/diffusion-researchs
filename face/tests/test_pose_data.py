"""Synthetic pairing, enrollment and source integrity."""

import hashlib
import json

import numpy as np
import pytest

from face.studies.pose_data import SEED, SOURCES, enrollment, load, parse


def _pairs():
    ff = [(i, i + 1) for i in range(5)] + [(0, 9)]
    fp = [(0, 6), (1, 7), (2, 8), (9, 6), (9, 7), (9, 8)]
    one = np.array([ff, fp])
    pairs = np.stack((one, one + 10), axis=1)
    truth = np.all(pairs % 10 != 9, axis=-1)
    return pairs, truth


def test_transitive_enrollment_filters_small_components_and_replays_order():
    pairs, truth = _pairs()
    groups = enrollment(pairs, truth)
    rng = np.random.default_rng(SEED)
    assert list(map(len, groups)) == [1, 1]
    for fold, people in enumerate(groups):
        f, p = people[0]
        np.testing.assert_array_equal(f, rng.permutation(np.arange(6) + 10 * fold))
        np.testing.assert_array_equal(p, rng.permutation(np.arange(6, 9) + 10 * fold))


@pytest.mark.parametrize(
    ("edge", "replacement", "message"),
    [
        ((0, 1, 0), (0, 11), "Cross-fold"),
        ((0, 0, 5), (0, 5), "Conflict"),
        ((1, 0, 1), (1, 2), "Inconsistent pose"),
    ],
)
def test_bad_components(edge, replacement, message):
    pairs, truth = _pairs()
    pairs[edge] = replacement
    with pytest.raises(ValueError, match=message):
        enrollment(pairs, truth)


def test_binary_and_cache_pins(tmp_path):
    # Synthetic BINSTRING and boolean opcodes, parsed without unpickling.
    raw = b"T\1\0\0\0\xff\x89" * 14000 + b"\x88\x89" * 3500 + b"."
    digest = hashlib.sha256(raw).hexdigest()
    items, labels = parse(raw, digest)
    assert items == [b"\xff"] * 14000 and labels.shape == (10, 700)
    assert np.all(labels.sum(1) == 350)
    with pytest.raises(ValueError, match="Different pair protocol"):
        parse(raw[:-1], digest)
    info = {"sources": SOURCES, "seed": SEED, "pair_cache": digest}
    (tmp_path / "metadata.json").write_text(json.dumps(info))
    (tmp_path / "pairs.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Wrong cache"):
        load(tmp_path)
