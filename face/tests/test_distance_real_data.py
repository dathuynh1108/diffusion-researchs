"""Synthetic RecordIO fixtures only. No real imagery or labels in these tests."""

import io
import struct
import zipfile

import numpy as np
import pytest
from PIL import Image

from face.studies import distance_real_data as study


def _jpeg(channel):
    stream = io.BytesIO()
    Image.new("RGB", (112, 112), (channel, 30, 40)).save(stream, format="JPEG")
    return stream.getvalue()


def _record(key, label, payload):
    size = 24 + len(payload)
    frame = struct.pack("<IIIfQQ", study.MAGIC, size, 0, label, key, 0)
    return frame + payload + bytes((-size) % 4)


def test_index_key_zero_at_tail_and_contiguous_identity_ranges():
    def header(start, stop):
        return struct.pack("<IIIfQQff", study.MAGIC, 32, 2, 0, 0, 0, start, stop)

    body = header(1, 3) + header(3, 6)
    got = study._ranges(body + header(6, 8), 5, 2)
    np.testing.assert_array_equal(got, [[1, 3], [3, 6]])
    with pytest.raises(ValueError, match="Noncontiguous"):
        study._ranges(body + header(5, 8), 5, 2)
    with pytest.raises(ValueError, match="Noncontiguous"):
        study._ranges(header(1, 2) + header(3, 6) + header(6, 8), 5, 2)
    with pytest.raises(ValueError, match="Invalid identity"):
        study._ranges(header(1, 2.5) + header(2.5, 6) + header(6, 8), 5, 2)


def test_ordered_stream_lookup_validates_key_label_and_padding():
    blob = _jpeg(100)
    entries = [_record(i, i // 2, blob) for i in range(1, 6)]
    offsets = np.cumsum([0, *map(len, entries)])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(study.REC, b"".join(entries))
    draw = [(2, np.array([5, 4])), (1, np.array([3, 2]))]
    with zipfile.ZipFile(buf) as archive:
        selected = study._compressed(archive, offsets, draw)
    assert selected == {i: blob for i in range(2, 6)}
    for payload, key, label in ((entries[0], 2, 0), (entries[0], 1, 1), (entries[0][:-1], 1, 0)):
        with pytest.raises(ValueError, match="metadata mismatch"):
            study._image(payload, key, label)
    with pytest.raises(ValueError, match="Truncated"):
        study._skip(io.BytesIO(b"a"), 2)


def test_draw_sorted_eligibility_and_deterministic_random_replacement_order():
    table = np.array([[1, 15], [15, 35], [35, 57], [57, 60], [60, 90], [90, 112]])
    eligible, rows = study.selection(table, count=3)
    assert eligible == 4
    rng = np.random.default_rng(7301)
    identities = rng.permutation([1, 2, 4, 5])[:3]
    assert [s for s, _ in rows] == list(identities)
    for s, keys in rows:
        np.testing.assert_array_equal(keys, rng.permutation(np.arange(*table[s])))
    with pytest.raises(ValueError, match="Insufficient eligible"):
        study.selection(table, count=5)


def test_duplicate_pixels_across_people_and_within_person():
    a, b, c = map(_jpeg, (10, 100, 240))
    records = {0: a, 1: b, 2: b + b"metadata", 3: c}
    seen = set()
    study._unique([0], records, seen, count=1)
    chosen, skipped = study._unique([0, 1, 2, 3], records, seen, count=2)
    assert skipped == 2 and len(seen) == 3
    assert chosen[0][0, 0, 0] < chosen[1][0, 0, 0]
    assert study._unique([0, 1, 2, 3], records, seen, count=1) == (None, 4)
    pending = set()
    assert study._unique([1, 2], records, pending, count=2) == (None, 1)
    assert not pending


def test_never_overwrite_cache_or_unpickle_unknown_model(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"unexpected")
    with pytest.raises(FileExistsError):
        study.prepare(tmp_path, model, tmp_path, "cpu")
    with pytest.raises(ValueError, match="Wrong A0"):
        study.prepare(tmp_path, model, tmp_path / "cache", "cpu")


def test_exhausted_slot_replaced_in_place_without_poisoning_next_slot(monkeypatch):
    monkeypatch.setattr(study, "PEOPLE", 2)
    records = {i: _jpeg(10 + i * 4) for i in range(40)}
    # The first identity has only one distinct image. Its partial set cannot
    # block the next valid selection. The third entry supplies its replacement.
    draw = [(0, [0] * 20), (1, list(range(20))), (2, list(range(20, 40)))]

    def check_order(net, panel, people, views, device, batch_size):
        assert list(people) == [0, 1]
        assert panel.labels == [0] * 20 + [1] * 20
        assert panel.rgb[0][0, 0, 0] > panel.rgb[20][0, 0, 0]
        return np.zeros((2, 20, 512)), {}

    monkeypatch.setattr(study.data, "_encode", check_order)
    result = study._encode(None, draw, records, "cpu")
    assert result[2:] == (0, 0, 1, 19)
    with pytest.raises(ValueError, match="Insufficient replacement"):
        study._encode(None, draw[:2], records, "cpu")
