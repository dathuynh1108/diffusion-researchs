"""Synthetic validation-only spectrum checks without real training outputs."""

import csv
import sys
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import image_spectrum as spectrum


def _unit(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def test_constant_non_axis_samples_have_no_variance_or_spurious_rank():
    x = _unit(np.full((7, 10, 3), 0.5))
    r = spectrum.summarize(x)
    assert r["constant"] and r["constant_owners"] == len(x)
    assert r["trace"] == r["within_trace"] == r["between_trace"] == 0
    assert r["participation_ratio"] == r["effective_rank"] == 0
    assert r["between_participation_ratio"] == 0
    assert r["within_fraction"] is None
    assert r["within_rms"] == r["owner_rms_sd"] == 0
    assert r["same_cosine"] == r["different_cosine"] == 1


def test_each_class_collapses_to_a_distinct_point():
    x = np.repeat(np.eye(5)[:, None], 10, axis=1)
    r = spectrum.summarize(x)
    assert not r["constant"] and r["constant_owners"] == 5
    assert r["within_fraction"] == r["within_rms"] == 0
    assert_allclose(r["trace"], 0.8)
    assert_allclose(
        [
            r["effective_rank"],
            r["participation_ratio"],
            r["between_participation_ratio"],
        ],
        4,
    )
    assert_allclose([r["same_cosine"], r["different_cosine"]], [1, 0], atol=1e-14)


def test_equal_centers_with_different_views_retain_only_within_variation():
    x = np.array([[[1.0, 0.0], [-1.0, 0.0]], [[0.0, 1.0], [0.0, -1.0]]])
    r = spectrum.summarize(x)
    assert r["within_fraction"] == r["within_rms"] == 1
    assert r["between_participation_ratio"] == r["between_trace"] == 0
    assert r["same_cosine"] == -1 and r["different_cosine"] == 0
    assert r["participation_ratio"] == 2


def test_tiny_nonzero_spread_is_not_classified_as_constant():
    x = np.array([[[1.0, 0.0], [1.0, 1e-10]], [[1.0, 0.0], [1.0, -1e-10]]])
    r = spectrum.summarize(x)
    assert not r["constant"] and r["constant_owners"] == 0
    assert_allclose(r["trace"], 5e-21)
    assert_allclose(r["within_fraction"], 0.5)
    assert_allclose(r["participation_ratio"], 1)


def test_covariance_ranks_and_cosines_against_direct_small_panel():
    x = _unit(np.random.default_rng(483).normal(size=(9, 4, 7)))
    x[0] = x[0, 0]
    r = spectrum.summarize(x)
    n, k, d = x.shape
    flat = x.reshape(-1, d)
    i, j = np.triu_indices(n * k, 1)
    same = i // k == j // k
    cosine = (flat @ flat.T)[i, j]
    assert_allclose(r["same_cosine"], cosine[same].mean(), atol=1e-14)
    assert_allclose(r["different_cosine"], cosine[~same].mean(), atol=1e-14)
    cov = np.cov(flat, rowvar=False, bias=True)
    means = x.mean(axis=1)
    between = np.cov(means, rowvar=False, bias=True)
    for key, mat in (
        ("participation_ratio", cov),
        ("between_participation_ratio", between),
    ):
        assert_allclose(r[key], np.trace(mat) ** 2 / np.trace(mat @ mat))
    p = np.linalg.svd(cov, compute_uv=False) / np.trace(cov)
    assert_allclose(r["effective_rank"], np.prod(p ** (-p)))
    assert_allclose(r["trace"], np.trace(cov))
    assert_allclose(r["within_fraction"], 1 - np.trace(between) / np.trace(cov))
    radii = np.linalg.norm(x - means[:, None], axis=(1, 2)) / np.sqrt(k)
    assert_allclose(r["owner_rms_mean"], radii.mean())
    assert_allclose(r["owner_rms_sd"], radii.std())
    assert_allclose(r["within_rms"], np.sqrt(np.mean(radii**2)))
    assert r["constant_owners"] == 1


def test_cli_reads_only_val_and_reports_every_arm(tmp_path, monkeypatch):
    out = tmp_path / "report.csv"
    x = _unit(np.ones((3, 2, 4), dtype=np.float32))
    monkeypatch.setattr(spectrum, "SHAPE", x.shape)
    for seed, arm in product(spectrum.SEEDS, spectrum.ARMS):
        folder = tmp_path / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        # The test member is deliberately unreadable with allow_pickle=False.
        np.savez(folder / f"{arm}.npz", val=x, test=np.array([None], dtype=object))
    monkeypatch.setattr(
        sys,
        "argv",
        ["image_spectrum", "--embeddings", str(tmp_path), "--out", str(out)],
    )
    spectrum.main()
    with out.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    assert [(int(r["seed"]), r["arm"]) for r in rows] == list(
        product(spectrum.SEEDS, spectrum.ARMS)
    )
    assert all(r["within_fraction"] == "" and r["constant"] == "True" for r in rows)
    with pytest.raises(FileExistsError):
        spectrum.run(tmp_path, out)


def test_invalid_data_or_incomplete_panel_does_not_publish(tmp_path):
    x = np.ones((2, 2, 1))
    for bad in (x[:1], x[:, :1], x[..., 0], x * np.nan, x * 0):
        with pytest.raises(ValueError):
            spectrum.summarize(bad)
    out = tmp_path / "report.csv"
    with pytest.raises(FileNotFoundError):
        spectrum.run(tmp_path, out)
    folder = tmp_path / "seed-42"
    folder.mkdir()
    np.savez(folder / "A0.npz", val=x)
    with pytest.raises(ValueError, match="shape"):
        spectrum.run(tmp_path, out)
    assert not out.exists()
