"""Independent synthetic controls for the MUCT eigenspace diagnostic."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import camera_scores
from face.studies import transfer_overlap as overlap


def _sample(seed=9):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12, 10, 2, 6))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.mark.parametrize("variants", [1, 2])
def test_balanced_scatter_decomposition(variants):
    x = _sample()[:, :, :variants]
    expected = overlap._scatter(x)
    centers = x.mean((1, 2), keepdims=True)
    residuals = x - centers
    for key, z in (
        ("within", residuals),
        ("residual", residuals - residuals.mean(0)),
        ("between", np.broadcast_to(centers - centers.mean(0), x.shape)),
        ("total", x - x.mean((0, 1, 2))),
    ):
        rows = z.reshape(-1, z.shape[-1])
        assert_allclose(expected[key], rows.T @ rows, atol=1e-12)


def test_null_preserves_conditions_and_pairs_while_breaking_links():
    x = _sample()
    order = overlap._orders(np.random.default_rng(8), x)
    for column in order.T:
        assert_array_equal(np.sort(column), np.arange(len(x)))
    assert not np.array_equal(order[:, 0], order[:, 1])
    changed = x[order, np.arange(x.shape[1])]
    assert_allclose(x.mean(0), changed.mean(0), atol=1e-12)
    before, after = overlap._scatter(x), overlap._scatter(changed)
    assert_allclose(before["total"], after["total"], atol=1e-12)
    assert not np.allclose(before["within"], after["within"])
    got = overlap._shuffle(x, before["total"], order)
    assert_allclose(got, after["within"], atol=1e-12)


def test_projector_and_capture_against_dense_trace(monkeypatch):
    monkeypatch.setattr(overlap, "RANKS", (1, 3, 5))
    a = overlap._scatter(_sample())
    b = overlap._scatter(_sample(77))
    u = overlap._basis(a["within"])
    v = overlap._basis(b["within"])
    actual = overlap._measure(u, v, b, (b, v))
    for row, k in zip(actual, overlap.RANKS, strict=True):
        p = u[:, :k] @ u[:, :k].T
        q = v[:, :k] @ v[:, :k].T
        assert_allclose(row[0], np.trace(p @ q) / k)
        for j, key in ((1, "within"), (2, "between"), (4, "residual")):
            assert_allclose(row[j], np.trace(p @ b[key]) / np.trace(b[key]))
        assert_allclose(row[3], row[1] - row[2])
        assert_allclose(row[-3:], row[:3])


def test_shared_camera_effect_is_removed_and_identity_axis_is_distinct(monkeypatch):
    monkeypatch.setattr(overlap, "RANKS", (1,))
    x = np.zeros((10, 5, 1, 3))
    x[:, :, 0, 0] = np.arange(10)[:, None]
    x[:, :, 0, 1] = 3 * np.arange(5)[None]
    x[:, :, 0, 2] = ((-1.0) ** np.arange(10)[:, None]) * np.arange(-2, 3)[None]
    scatters = overlap._scatter(x)
    for key, index in (("between", 0), ("within", 1), ("residual", 2)):
        assert_allclose(abs(overlap._basis(scatters[key])[:, 0]), np.eye(3)[index])


def test_loader_reads_only_development_indices(monkeypatch):
    selected = camera_scores.split(np.arange(276))[0]
    indexed = []

    class GuardedPanel:
        shape = (276, 10, 512)
        dtype = np.dtype("float32")
        flags = np.empty(1).flags

        def reshape(self, *shape):
            assert shape == self.shape
            return self

        def __len__(self):
            return self.shape[0]

        def __getitem__(self, ix):
            assert np.isin(ix, selected).all()
            indexed.extend(ix)
            data = np.zeros((len(ix), 10, 512), dtype=np.float32)
            data[:, :, 0] = 1
            return data

    def load(path, *, mmap_mode, allow_pickle):
        assert mmap_mode == "r" and not allow_pickle
        return GuardedPanel()

    monkeypatch.setattr(np, "load", load)
    fit, val = overlap._load("synthetic")
    assert fit.shape == val.shape == (69, 10, 512)
    assert_array_equal(indexed, selected)


def test_paired_null_summary_on_synthetic_views(tmp_path, monkeypatch):
    monkeypatch.setattr(overlap, "RANKS", (1, 3))
    monkeypatch.setattr(overlap.image_train, "SEEDS", (42, 43))

    def load(path):
        seed = int(path.stem.split("-")[-1])
        side = int("flip" in path.name)
        return tuple(_sample(i)[:, :, side] for i in (seed, seed + 10))

    monkeypatch.setattr(overlap, "_load", load)
    out = tmp_path / "overlap"
    overlap.run(tmp_path, out, draws=4)
    with (out / "validation.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 3 * 2 * 7
    assert {r["mode"] for r in rows} == {"original", "augmented"}
    for key in ("within", "shuffle_mean"):
        selected = [
            r
            for r in rows
            if r["basis"] == key and r["mode"] == "original" and r["rank"] == "1"
        ]
        a, b, mean = (float(r["overlap"]) for r in selected)
        assert_allclose((a + b) / 2, mean)
    with pytest.raises(FileExistsError):
        overlap.run(tmp_path, out, draws=4)
