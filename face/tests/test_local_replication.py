"""Synthetic checks for the independent replication draw and ordered cache."""

import hashlib
import json

import numpy as np
import pytest

from face.studies import local_replication as study


def test_all_reserve_boundaries_and_no_labels_repeated():
    draw = [(i, None) for i in range(3520, 16960)]
    (first, second), holdout, test = study.partition(draw)
    assert (first[0][0], second[0][0], holdout[0][0]) == (3520, 5760, 8000)
    assert holdout[-1][0] == 12479
    assert [test[i][0] for i in (0, 3999, 4000, -1)] == [12480, 16479, 16480, 16959]
    with pytest.raises(ValueError, match="Incomplete"):
        study.partition(draw[:-1])
    with pytest.raises(ValueError, match="Repeated"):
        study.partition(draw[:-1] + [draw[0]])


def test_third_panel_is_replayed_with_earlier_exclusions_without_inference(monkeypatch):
    monkeypatch.setattr(study.panel.motion, "PEOPLE", 1)
    monkeypatch.setattr(study.panel, "PEOPLE", 2)
    monkeypatch.setattr(study.panel, "VIEWS", 2)
    pixels = np.arange(8, dtype=np.uint8).reshape(4, 2, 1)
    previous = {hashlib.sha256(im).digest() for row in pixels[:2] for im in row}
    monkeypatch.setattr(study.panel, "prior_inventory", lambda *_: previous.copy())
    monkeypatch.setattr(study, "HOLDOUT_RGB", hashlib.sha256(pixels[2:]).hexdigest())

    def replay(draw, compressed, prior):
        assert prior == previous
        return draw, {}, 0

    monkeypatch.setattr(study.panel, "holdout", replay)
    actual = study.prior_inventory((), pixels[2:], {})
    assert len(actual) == 8 and previous < actual
    with pytest.raises(ValueError, match="Holdout RGB mismatch"):
        study.prior_inventory((), pixels[:2], {})


def test_cache_loaders_cannot_accidentally_swap_test_draws(monkeypatch, tmp_path):
    monkeypatch.setattr(study.panel, "PEOPLE", 2)
    meta = dict(study.provenance(), accepted=32, failed=0)
    for name, columns in (("mbf", 512), ("a0", 512), ("geometry", 2)):
        values = np.zeros((2, 16, columns), dtype=np.float32)
        values[..., 0] = 1
        np.save(tmp_path / (name + ".npy"), values)
        meta[name + "_sha256"] = hashlib.sha256(values).hexdigest()
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    _, geometry, features = study.load(tmp_path)
    assert geometry.shape == (2, 2, 8, 2) and geometry.dtype == np.float64
    assert features["mbf"].shape == features["a0"].shape == (2, 2, 8, 512)
    with pytest.raises(ValueError, match="provenance"):
        study.panel.load(tmp_path)
    path.write_text(json.dumps({**meta, **study.panel.provenance()}))
    with pytest.raises(ValueError, match="provenance"):
        study.load(tmp_path)
    study.panel.load(tmp_path)


def test_replication_refuses_existing_output(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    with pytest.raises(FileExistsError):
        study.prepare(None)
