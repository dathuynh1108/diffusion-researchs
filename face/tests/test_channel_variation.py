"""Synthetic checks for the fixed-head channel variance audit."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import channel_variation as audit


@pytest.mark.parametrize("panel", ["muct", "fei"])
def test_orthogonal_decomposition_and_cross_owner_identity(panel):
    x = np.random.default_rng(32).normal(size=(13, 10, 7))
    energy = audit.traces(x + 13, panel)
    assert_allclose(energy["total"], x.var((0, 1)).sum())
    assert_allclose(energy["between"], x.mean(1).var(0).sum())
    assert_allclose(energy["within"], x.var(1).sum() / len(x))
    assert_allclose(energy["total"], energy["between"] + energy["within"])
    assert_allclose(energy["within"], energy["condition"] + energy["interaction"])
    assert_allclose(
        energy["within"],
        sum(v for k, v in energy.items() if k.startswith("within_view_")),
    )
    w = x - x.mean(1, keepdims=True)
    gram = w.reshape(len(x), -1) @ w.reshape(len(x), -1).T
    expected = gram[~np.eye(len(x), dtype=bool)].mean() / 10
    assert_allclose(energy["condition_cross"], expected)
    assert ("camera" in energy) == (panel == "muct")


def test_camera_and_owner_interactions_in_light_first_order():
    owners = np.array([-1, 1])[:, None, None]
    lights = np.array([-1, 1])[None, :, None]
    cameras = np.arange(-2, 3)[None, None, :]
    x = (2 + 3 * owners) * cameras + (4 + 5 * owners) * lights
    x += (6 + 7 * owners) * cameras * lights
    e = audit.traces(x.reshape(2, 10, 1), "muct")
    assert_allclose(e["camera"], 2 * 2**2)
    assert_allclose(e["endpoint"], 4**2)
    assert_allclose(e["camera_endpoint"], 2 * 6**2)
    assert_allclose(e["owner_camera"], 2 * 3**2)
    assert_allclose(e["owner_endpoint"], 5**2)
    assert_allclose(e["owner_camera_endpoint"], 2 * 7**2)


def test_prediction_can_remove_camera_while_increasing_between():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(21, 10, 7))
    mean = x.mean(1, keepdims=True)
    p = (x - mean).mean(0) - 0.5 * mean
    matrix = rng.normal(size=(7, 7))
    table = audit.measure("muct", x, p, matrix)
    assert_allclose(table["condition"]["removed"], 1)
    assert_allclose(table["interaction"]["removed"], 0, atol=1e-12)
    assert_allclose(table["between"]["removed"], 1 - 1.5**2)
    z = (x - p) @ matrix
    final = z / np.linalg.norm(z, axis=-1, keepdims=True)
    assert_allclose(table["total"]["final"], final.var((0, 1)).sum())


def test_fixed_head_and_only_original_test_views(monkeypatch, tmp_path):
    rng = np.random.default_rng(17)
    z = rng.normal(size=(8, 3, 10, 7))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    u = rng.normal(size=z.shape)
    head = {
        "mu_z": z[:2, 0].mean((0, 1)),
        "mu_u": u[:2, 0].mean((0, 1)),
        "B": rng.normal(size=(7, 7)),
        "matrix": rng.normal(size=(7, 7)),
    }
    check = np.array([5, 4, 7, 6])
    x = z[check, 0]
    v = u[check, 0]
    final = audit.channel_export._project(x, v, head)
    z[:4], u[:4] = np.nan, np.nan
    z[:, 1:], u[:, 1:] = np.nan, np.nan
    monkeypatch.setattr(audit.channel_transfer, "split", lambda p: ([], [], check))
    monkeypatch.setattr(audit.channel_transfer, "features", lambda *args: (z, u))
    monkeypatch.setattr(audit.channel_export, "_head", lambda path: (head, 0.1))
    monkeypatch.setattr(audit.image_train, "SEEDS", (42,))
    out = tmp_path / "result"
    audit.run(tmp_path, out)
    with (out / "test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * (22 + 16)
    for row in rows:
        if row["component"] == "within":
            assert_allclose(float(row["before"]), x.var(1).sum() / len(x))
            assert_allclose(float(row["final"]), final.var(1).sum() / len(x))
    with pytest.raises(FileExistsError):
        audit.run(tmp_path, out)


@pytest.mark.parametrize("shape", [(1, 10, 7), (3, 9, 7), (4, 3, 10, 7)])
def test_reject_incomplete_panel(shape):
    with pytest.raises(ValueError):
        audit.traces(np.ones(shape), "muct")
