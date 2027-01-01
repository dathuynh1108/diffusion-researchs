"""Synthetic checks for ordered impostor recurrence across disjoint photos."""

import csv

import numpy as np
import pytest

from face.studies import pose_overlap as study


def test_exact_directed_ranks_and_different_anchor_control():
    rng = np.random.default_rng(701)
    x, y = rng.normal(size=(2, 46, 14))
    a = study._ranks(x, y)
    b = study._ranks(y, x)
    scores = x @ y.T
    np.fill_diagonal(scores, -np.inf)
    order = np.argsort(-scores, axis=1)
    np.testing.assert_array_equal(a.first, order[:, 0])
    np.testing.assert_array_equal(a.five, np.argsort(order, axis=1) < 5)
    np.testing.assert_array_equal(
        np.flatnonzero(a.tail), np.sort(np.argsort(-scores.ravel())[:2])
    )
    np.testing.assert_array_equal(a.tail.T, b.tail)
    hit, five, other, extreme, covered = study._hits(a, b)
    brute = [
        a.first[k] == j
        for i, j in enumerate(b.first)
        for k in range(len(x))
        if k not in (i, j)
    ]
    assert other == pytest.approx(np.mean(brute))
    assert hit <= five
    assert extreme == (a.tail & b.tail).sum() / 2
    assert covered == (a.five & b.tail).sum() / 2
    with pytest.raises(ValueError, match="Tied"):
        study._ranks(np.eye(46), np.eye(46))


def test_camera_changes_keep_roles_and_are_disjoint():
    pairs = dict(study._controls(2, 4))
    assert pairs["matched"] == [(2, 4)] and pairs["swapped"] == [(4, 2)]
    assert len(pairs["disjoint"]) == 6
    assert all(i != j and {i, j}.isdisjoint({2, 4}) for i, j in pairs["disjoint"])
    assert pairs["change_query"] == [(i, 4) for i in (0, 1, 3)]
    assert pairs["change_gallery"] == [(2, j) for j in (0, 1, 3)]
    assert dict(study._controls(0, 0))["disjoint"] == [(i, i) for i in range(1, 5)]


def test_first_light_centroid_excludes_target_cameras_and_last_light():
    rng = np.random.default_rng(725)
    x = rng.normal(size=(46, 2, 5, 14))

    def probe():
        return {key: row for i, j, key, _, row in study._probes(x) if (i, j) == (0, 1)}

    before = probe()
    x[:, 0, :2] *= -1
    x[:, 1, 2:] = rng.normal(size=x[:, 1, 2:].shape)
    after = probe()
    np.testing.assert_array_equal(
        before["centroid_disjoint"], after["centroid_disjoint"]
    )
    np.testing.assert_array_equal(before["disjoint"], after["disjoint"])


def test_split_no_pooling_and_perfect_camera_specific_overlap(tmp_path, monkeypatch):
    rng = np.random.default_rng(914)
    x = rng.normal(size=(92, 2, 5, 16))
    cal, _ = study.camera_scores.split(np.arange(len(x)))
    x[cal, 1] = x[cal, 0]
    monkeypatch.setattr(study.image_train, "SEEDS", (42,))
    monkeypatch.setattr(study.camera_study, "_panel", lambda *_: x)
    out = tmp_path / "out"
    study.run(tmp_path, out)
    with (out / "summary.csv").open() as f:
        rows = {(r["split"], r["stratum"], r["source"]): r for r in csv.DictReader(f)}
    match = rows["cal", "cross", "matched"]
    assert int(match["target_pairs"]) == 20
    assert float(match["top1"]) == float(match["tail_overlap"]) == 1
    assert float(rows["cal", "cross", "disjoint"]["top1"]) < 0.1
    assert float(rows["check", "cross", "matched"]["top1"]) < 0.1
    with pytest.raises(FileExistsError):
        study.run(tmp_path, out)
