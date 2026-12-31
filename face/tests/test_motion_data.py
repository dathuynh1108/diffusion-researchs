"""Synthetic tests for the disjoint MS1MV2 screen and small-canvas detector."""

import hashlib
import io

import numpy as np
import pytest
import torch
from PIL import Image

from face.studies import motion_data as study


def jpeg(values):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(values, dtype=np.uint8)).save(buf, format="JPEG", quality=97)
    return buf.getvalue()


def test_motion_slice_keeps_e5_twenty_view_eligibility_and_rng_state():
    counts = np.array([19, 20, 17, 21, 23, 24, 27])
    table = np.c_[counts.cumsum() - counts + 1, counts.cumsum() + 1]
    eligible, part = study.selection(table, start=2, count=2, reserve=1)
    _, full = study.source.selection(table, count=5)
    assert eligible == 5
    assert len(part) == 3
    assert {i for i, _ in part}.isdisjoint(i for i, _ in full[:2])
    for (i, keys), (j, expected) in zip(part, full[2:], strict=True):
        assert i == j
        np.testing.assert_array_equal(keys, expected)


def test_exact_global_and_near_only_within_a_person_and_no_partial_update():
    y, x = np.indices((112, 112))
    a = jpeg(x)
    near = jpeg(x + 10)
    records = {0: a, 1: a + b"trailing metadata", 2: near, 3: jpeg(y), 4: jpeg(0 * x)}
    seen = set()
    images, skipped = study.unique([0, 1, 2, 4], records, seen, count=2)
    assert images is None and not seen
    assert skipped == {"exact": 1, "near": 1, "flat": 1}
    images, skipped = study.unique([0, 1, 2, 4, 3], records, seen, count=2)
    assert len(images) == len(seen) == 2
    assert skipped == {"exact": 1, "near": 1, "flat": 1}
    images, skipped = study.unique([1, 2], records, seen, count=1)
    assert len(images) == 1 and len(seen) == 3
    assert skipped == {"exact": 1}


@pytest.mark.parametrize("level", [0, 1, 2])
def test_small_detector_anchor_decoding(level):
    outputs = [
        np.zeros((2 * (160 // stride) ** 2, cols), dtype=np.float32)
        for cols in (1, 4, 10)
        for stride in (8, 16, 32)
    ]
    assert study.proposal(outputs) == (0, 0)
    outputs[level][13] = 0.5
    assert study.proposal(outputs) == (0, 0)
    offsets = outputs[6 + level][13]
    offsets[:6] = [-2, 0, 2, 0, -1, 1]
    assert study.proposal(outputs) == (0.5, -0.25)
    outputs[level] = outputs[level][:-1]
    with pytest.raises(ValueError, match="anchors"):
        study.proposal(outputs)


def test_exhaustion_uses_next_reserve_in_place(monkeypatch):
    monkeypatch.setattr(study, "PEOPLE", 2)
    monkeypatch.setattr(study, "VIEWS", 2)
    y, x = np.indices((112, 112))
    records = {i: jpeg(values) for i, values in enumerate([x, y, 255 - y, 255 - x])}
    draw = [(0, [0, 0]), (1, [2, 3]), (2, [0, 1])]
    pixels, skipped = study.panel(draw, records)
    assert skipped == {"exact": 1, "near": 0, "flat": 0, "exhausted": 1}
    assert pixels[0].mean() < pixels[1].mean()
    with pytest.raises(ValueError, match="Reserve exhausted"):
        study.panel(draw[:2], records)


def test_mbf_keeps_original_rgb_and_partial_last_batch():
    images = np.random.default_rng(8).integers(0, 256, size=(17, 112, 112, 3), dtype=np.uint8)

    def model(batch):
        assert batch.shape[1:] == (3, 112, 112)
        features = batch.reshape(len(batch), 3, -1)[:, :, :170].reshape(len(batch), -1)
        return torch.nn.functional.pad(features, (0, 2))

    expected = study.pose_data.encode(images, model, "cpu")
    np.testing.assert_array_equal(study.mbf_features(images, model), expected)


def test_replica_counts_rgb_overlap_without_resampling_or_using_first_reserve(monkeypatch):
    monkeypatch.setattr(study, "PEOPLE", 1)
    monkeypatch.setattr(study, "VIEWS", 2)
    monkeypatch.setattr(study, "RESERVE", 1)
    y, x = np.indices((112, 112))
    records = {i: jpeg(values) for i, values in enumerate([x, y, 255 - x, 255 - y])}
    records[4] = records[0] + b"same decoded pixels"
    draw = [(0, [0, 1]), (1, [2, 3]), (2, [4, 3]), (3, [1, 2])]
    original, _ = study.panel(draw[:2], records)
    first = hashlib.sha256(original).hexdigest()
    independent, _ = study.panel(draw[2:], records)
    replica, skipped, overlap = study.replica_panel(draw, records, first)
    np.testing.assert_array_equal(replica, independent)
    assert overlap == 1 and not sum(skipped.values())
    with pytest.raises(ValueError, match="RGB mismatch"):
        study.replica_panel(draw, records, "wrong")
    with pytest.raises(ValueError, match="Repeated label"):
        study.replica_panel(draw[:2] * 2, records, first)
    with pytest.raises(ValueError, match="Incomplete"):
        study.replica_panel(draw[:3], records, first)


def test_previous_cache_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    monkeypatch.setattr(study, "REPLICA", tmp_path / "replica")
    with pytest.raises(FileExistsError):
        study.prepare(None)
    study.REPLICA.mkdir()
    with pytest.raises(FileExistsError):
        study.prepare(None, replica=True)
