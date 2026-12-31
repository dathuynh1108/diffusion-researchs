"""Synthetic fixtures for the fresh audit panel and frozen RGB exclusions."""

import hashlib
import json

import numpy as np
import pytest

from face.studies import axis_panel as study


def test_nominal_audit_and_reserve_never_cross_previous_boundaries():
    draw = [(i, None) for i in range(3520, 21440)]
    (first, second), holdout, replica, audit = study.partition(draw)
    assert [part[0][0] for part in (first, second, holdout, replica)] == [3520, 5760, 8000, 12480]
    assert replica[-1][0] == 16959
    assert [audit[i][0] for i in (0, 3999, 4000, -1)] == [16960, 20959, 20960, 21439]
    with pytest.raises(ValueError, match="Incomplete"):
        study.partition(draw[:-1])
    with pytest.raises(ValueError, match="Repeated"):
        study.partition(draw[:-1] + [draw[0]])


def test_replay_enforces_the_fourth_draw_order_and_disjointness(monkeypatch):
    monkeypatch.setattr(study.panel.motion, "PEOPLE", 1)
    monkeypatch.setattr(study.panel, "PEOPLE", 2)
    monkeypatch.setattr(study.panel, "VIEWS", 2)
    images = np.arange(12, dtype=np.uint8).reshape(6, 2, 1)
    seen = {hashlib.sha256(x).digest() for row in images[:4] for x in row}
    monkeypatch.setattr(study.replication, "prior_inventory", lambda *_: seen.copy())
    monkeypatch.setattr(study, "REPLICATION_RGB", hashlib.sha256(images[4:]).hexdigest())

    def replay(draw, compressed, prior):
        assert prior == seen
        return draw, {}, 0

    monkeypatch.setattr(study.panel, "holdout", replay)
    combined = study.prior_inventory(None, None, images[4:], {})
    assert len(combined) == 12 and seen < combined
    with pytest.raises(ValueError, match="RGB mismatch"):
        study.prior_inventory(None, None, images[3:5], {})
    monkeypatch.setattr(study, "REPLICATION_RGB", hashlib.sha256(images[3:5]).hexdigest())
    with pytest.raises(ValueError, match="inventory"):
        study.prior_inventory(None, None, images[3:5], {})


def test_load_checks_audit_provenance_and_array_digests(tmp_path, monkeypatch):
    monkeypatch.setattr(study.panel, "PEOPLE", 2)
    meta = dict(study.provenance(), accepted=32, failed=0)
    assert len(meta["prior_ordered_rgb_sha256"]) == 4
    for name, width in (("geometry", 2), ("mbf", 512), ("a0", 512)):
        arr = np.zeros((2, 16, width), dtype=np.float32)
        arr[..., 0] = 1
        np.save(tmp_path / (name + ".npy"), arr)
        meta[name + "_sha256"] = hashlib.sha256(arr).hexdigest()
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    _, geometry, features = study.load(tmp_path)
    assert geometry.shape == (2, 2, 8, 2) and geometry.dtype == np.float64
    assert features["mbf"].shape == features["a0"].shape == (2, 2, 8, 512)
    with pytest.raises(ValueError, match="provenance"):
        study.replication.load(tmp_path)
    path.write_text(json.dumps(dict(meta, geometry_sha256="bad")))
    with pytest.raises(ValueError, match="array"):
        study.load(tmp_path)
    path.write_text(json.dumps({**meta, **study.replication.provenance()}))
    with pytest.raises(ValueError, match="provenance"):
        study.load(tmp_path)


def test_existing_audit_cannot_be_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    with pytest.raises(FileExistsError):
        study.prepare(None)
