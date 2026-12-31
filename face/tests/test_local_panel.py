"""Only synthetic examples exercise selection and the test-only cache contract."""

import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from face.studies import local_panel as study


def test_fixed_slices_include_the_end_of_both_reserves():
    draw = [(i, None) for i in range(3520, 12480)]
    (one, two), test = study.partition(draw)
    assert one[0][0] == 3520 and one[-1][0] == 5759
    assert two[0][0] == 5760 and two[-1][0] == 7999
    assert test[0][0] == 8000 and test[-1][0] == 12479
    assert test[study.PEOPLE][0] == 12000
    with pytest.raises(ValueError, match="Incomplete"):
        study.partition(draw[:-1])
    with pytest.raises(ValueError, match="Repeated label"):
        study.partition(draw[:-1] + [draw[0]])


def jpeg(gray):
    buffer = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8)).save(buffer, format="JPEG", quality=97)
    return buffer.getvalue()


def test_prior_exact_exclusion_and_no_cross_slot_replacements(monkeypatch):
    monkeypatch.setattr(study, "PEOPLE", 2)
    monkeypatch.setattr(study, "VIEWS", 2)
    monkeypatch.setattr(study, "RESERVE", 1)
    y, x = np.indices((112, 112))
    records = {i: jpeg(v) for i, v in enumerate([x, y, 255 - x, 255 - y, x + y])}
    previous = study.motion.unique([0], records, set(), count=1)[0][0]
    prior = {hashlib.sha256(previous).digest()}
    records[5] = records[0] + b"same pixels"
    draw = [(11, [5, 1]), (12, [2, 3]), (13, [1, 4])]
    pixels, skips, prior_hits = study.holdout(draw, records, prior)
    assert prior_hits == skips["exact"] == skips["exhausted"] == 1
    assert len(prior) == 1
    for i, keys in enumerate(([1, 4], [2, 3])):
        expected, _ = study.motion.unique(keys, records, set(), count=2)
        np.testing.assert_array_equal(pixels[i], expected)
    with pytest.raises(ValueError, match="reserve exhausted"):
        study.holdout(draw[:2] + [(13, [5, 1])], records, prior)


def test_prior_pixel_audit_requires_frozen_order(monkeypatch):
    monkeypatch.setattr(study.motion, "PEOPLE", 1)
    monkeypatch.setattr(study, "VIEWS", 2)
    panels = [np.array([[[i], [i + 1]]], dtype=np.uint8) for i in (1, 3)]
    monkeypatch.setattr(study.motion, "panel", lambda panel, _: (panel, {}))
    monkeypatch.setattr(study, "PRIOR_RGB", [hashlib.sha256(x).hexdigest() for x in panels])
    assert len(study.prior_inventory(panels, {})) == 4
    with pytest.raises(ValueError, match="Prior panel mismatch"):
        study.prior_inventory(panels[::-1], {})


def test_load_returns_ordered_halves_and_rejects_corrupt_arrays(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "PEOPLE", 2)
    meta = dict(study.provenance(), accepted=32, failed=0)
    for name, size in (("geometry", 2), ("mbf", 512), ("a0", 512)):
        values = np.zeros((2, 16, size), dtype=np.float32)
        if size == 2:
            values[..., 0] = 0.75
            values[..., 1] = np.arange(16)
        else:
            values[:, np.arange(16), np.arange(16)] = 1
        np.save(tmp_path / f"{name}.npy", values)
        meta[name + "_sha256"] = hashlib.sha256(values).hexdigest()
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    info, geometry, encoders = study.load(tmp_path)
    assert info == meta and geometry.shape == (2, 2, 8, 2) and geometry.dtype == np.float64
    assert geometry[0, 1, 0, 1] == 8
    assert set(encoders) == {"mbf", "a0"}
    assert encoders["a0"].shape == (2, 2, 8, 512)
    assert encoders["mbf"][1, 1, 0, 8] == 1
    path.write_text(json.dumps(dict(meta, cross_panel_exact_rgb_overlap=1)))
    with pytest.raises(ValueError, match="provenance"):
        study.load(tmp_path)
    path.write_text(json.dumps(dict(meta, mbf_sha256="wrong")))
    with pytest.raises(ValueError, match="holdout array"):
        study.load(tmp_path)
    path.write_text(json.dumps(dict(meta, failed=1)))
    with pytest.raises(ValueError, match="detector mask"):
        study.load(tmp_path)


def test_never_overwrite_earlier_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    with pytest.raises(FileExistsError):
        study.prepare(None)
