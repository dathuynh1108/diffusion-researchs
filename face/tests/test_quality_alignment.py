"""Synthetic Procrustes, per-image fusion and validation-only replay checks."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import quality_alignment as alignment


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _views():
    rng = np.random.default_rng(314)
    z = _unit(rng.normal(size=(17, 3, 5)))
    maps = [np.eye(5), np.linalg.qr(rng.normal(size=(5, 5)))[0], np.eye(5)[::-1]]
    maps[2][0] *= -1  # Include a reflection as well as a generic rotation.
    xs = [(z @ q) * rng.uniform(0.5, 3, size=(*z.shape[:2], 1)) for q in maps]
    return z, xs, maps


@pytest.mark.parametrize("fit", [alignment.fit, alignment.fit_centroids])
def test_procrustes_recovers_known_orthogonal_maps_with_nonfirst_anchor(fit):
    z, xs, maps = _views()
    copies = [x.copy() for x in xs]
    rotations = fit(xs, anchor=1)
    assert rotations.shape == (len(xs), 5, 5)
    assert_array_equal(rotations[1], np.eye(5))
    for q, r in zip(maps, rotations, strict=True):
        assert_allclose(q @ r, maps[1], atol=1e-12)
    assert_allclose(alignment.transform(xs, rotations), z @ maps[1], atol=1e-12)
    for x, original in zip(xs, copies, strict=True):
        assert_array_equal(x, original)


def test_centroid_alignment_removes_photo_order_but_retains_owner_order():
    _, xs, _ = _views()
    reordered = [xs[0], xs[1][:, ::-1], xs[2]]
    centroids = alignment.fit_centroids(reordered)
    assert_allclose(centroids, alignment.fit_centroids(xs), atol=1e-12)
    assert not np.allclose(alignment.fit(reordered), centroids)
    changed = alignment.fit_centroids([xs[0], xs[1][::-1], xs[2]])
    assert not np.allclose(changed, centroids)


def test_noisy_fit_optimum_and_independent_single_image_inference():
    _, xs, _ = _views()
    xs[1] = xs[1] + 0.1
    maps = alignment.fit(xs)
    assert_allclose(maps[:2], alignment.fit(xs[:2]), atol=1e-12)
    x, y = (_unit(v).reshape(-1, 5) for v in xs[:2])
    optimum = np.linalg.svd(y.T @ x, compute_uv=False).sum()
    assert_allclose(np.sum((y @ maps[1]) * x), optimum)
    new = [v[:4, :2] + 0.2 for v in xs]
    result = alignment.transform(new, maps)
    expected = _unit(sum(_unit(v) @ r for v, r in zip(new, maps, strict=True)))
    assert_allclose(result, expected, atol=1e-12)
    single = alignment.transform([v[:1, :1] for v in new], maps)
    assert_allclose(single[0, 0], result[0, 0], atol=1e-12)


def test_mean_scores_reproduces_each_pair_and_handles_different_scales():
    rng = np.random.default_rng(173)
    xs = [rng.normal(size=(9, 5, 6)) * scale for scale in (2, 0.1, 6, 3)]
    joint = alignment.mean_scores(xs)
    assert joint.shape == (9, 5, 24)
    assert_allclose(np.linalg.norm(joint, axis=2), 1)
    rows = joint.reshape(-1, 24)
    individuals = [_unit(x).reshape(-1, 6) for x in xs]
    assert_allclose(
        rows @ rows.T, np.mean([u @ u.T for u in individuals], 0), atol=1e-12
    )


def test_rank_deficient_inputs_and_single_model():
    x = np.array([[[1, 0, 0]]])
    y = np.array([[[0, 0, -1]]])
    assert_array_equal(alignment.fit([x]), np.eye(3)[None])
    assert_allclose(alignment.mean_scores([x]), x)
    rotations = alignment.fit([x, y])
    assert_allclose(rotations[1].T @ rotations[1], np.eye(3), atol=1e-12)
    assert_allclose(alignment.transform([x, y], rotations), x, atol=1e-12)


@pytest.mark.parametrize("anchor", [-1, 3, True, 1.0])
def test_invalid_anchor(anchor):
    with pytest.raises(ValueError, match="anchor"):
        alignment.fit(_views()[1], anchor)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [np.empty((0, 3, 4))],
        [np.eye(2)],
        [np.ones((1, 2, 3)), np.ones((2, 1, 3))],
        [np.ones((1, 2, 3), dtype=complex)],
        [np.zeros((1, 1, 3))],
        [np.full((1, 1, 3), np.nan)],
        [np.full((1, 1, 3), np.inf)],
    ],
)
def test_invalid_inputs(bad):
    for operation in (alignment.fit, alignment.fit_centroids, alignment.mean_scores):
        with pytest.raises(ValueError):
            operation(bad)


def test_rejects_wrong_maps_and_undefined_means():
    x = np.array([[[1.0, 0.0]]])
    for maps in (
        np.eye(2),
        np.eye(3)[None],
        2 * np.eye(2)[None],
        np.full((1, 2, 2), np.nan),
    ):
        with pytest.raises(ValueError):
            alignment.transform([x], maps)
    with pytest.raises(ValueError, match="nonzero"):
        alignment.transform([x, -x], np.repeat(np.eye(2)[None], 2, axis=0))
    with pytest.raises(ValueError, match="nonzero"):
        alignment.fit_centroids([np.concatenate([x, -x], axis=1)])


def test_validation_screen_on_val_only_archives(tmp_path, monkeypatch):
    train = (11, 4, 5)
    panels = {"balanced": (15, 8, 5), "five": (21, 5, 5)}
    monkeypatch.setattr(alignment, "_TRAIN", train)
    monkeypatch.setattr(alignment, "_VALIDATION", panels)
    rng = np.random.default_rng(873)
    for name in ("fit", "balanced", "score-a0"):
        (tmp_path / name).mkdir()
    for seed in (42, 43, 44, 45):
        folder = f"seed-{seed}"
        x = _unit(rng.normal(size=train)).astype("f")
        np.save(tmp_path / "fit" / f"{folder}.npy", x)
        head = CompactHead(np.diag([1, 2, 3, 4, 5]), np.zeros(5))
        head.save(tmp_path / "score-a0" / f"{seed}-full.npz")
        (tmp_path / "five" / folder).mkdir(parents=True)
        for name, shape in panels.items():
            path = f"{folder}.npz" if name == "balanced" else f"{folder}/A0.npz"
            np.savez(
                tmp_path / name / path, val=_unit(rng.normal(size=shape)).astype("f")
            )
    out = tmp_path / "summary" / "validation.csv"
    alignment.run(tmp_path, tmp_path, tmp_path, out)
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 36
    assert {r["panel"] for r in rows} == set(panels)
    assert {r["base"] for r in rows} == {"raw", "graph"}
    assert {r["method"] for r in rows} == {"scores", "image", "centroid"}
    for row in rows:
        k = int(row["models"])
        assert row["seeds"] == "+".join(map(str, range(42, 42 + k)))
        assert int(row["width"]) == (5 * k if row["method"] == "scores" else 5)
        assert 0 <= float(row["log_tar"]) <= float(row["roc_1000"]) <= 1
    with pytest.raises(FileExistsError):
        alignment.run(tmp_path, tmp_path, tmp_path, out)
