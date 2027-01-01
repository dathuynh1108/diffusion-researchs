"""Independent synthetic checks of one-step cosine distillation."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import quality_alignment as align
from face.studies import quality_distill as kd


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_group_losses_and_map_derivatives_against_explicit_pairs():
    rng = np.random.default_rng(237)
    x = rng.normal(size=(5, 3, 7))
    y = rng.normal(size=(5, 3, 21))
    direction = rng.normal(size=(7, 7))
    i, j = np.triu_indices(15, 1)
    genuine = i // 3 == j // 3
    t = _unit(y.reshape(15, -1))

    def dense(matrix):
        z = _unit(x.reshape(15, -1) @ matrix)
        err = np.square(z @ z.T - t @ t.T)[i, j]
        return np.array([err[genuine].mean(), err[~genuine].mean()])

    loss, grads, counts = kd.disagreement(x, y)
    assert_array_equal(counts, [30, 180])
    eye = np.eye(7)
    assert_allclose(loss, dense(eye), atol=1e-12)
    step = 1e-6 * direction
    numeric = (dense(eye + step) - dense(eye - step)) / 2e-6
    assert_allclose((grads * direction).sum((1, 2)), numeric, atol=1e-9)
    for mode, w, stats in kd.fit(x, y):
        weights = [0.5, 0.5] if mode == "balanced" else counts / counts.sum()
        assert_allclose(np.linalg.norm(w - eye, ord=2), 0.1)
        ratio = (weights @ dense(w)) / (weights @ loss)
        assert_allclose(stats["weighted_ratio"], ratio)
        assert ratio < 1


def test_other_seed_scores_are_invariant_to_teacher_coordinates_and_learner():
    rng = np.random.default_rng(37)
    xs = {s: rng.normal(size=(12, 3, 7)) for s in (42, 43, 44, 45)}
    targets = kd._teacher(xs, 43)
    joined = targets.reshape(36, 21)
    z = [_unit(xs[s]).reshape(36, 7) for s in (42, 44, 45)]
    assert_allclose(joined @ joined.T, np.mean([v @ v.T for v in z], 0), atol=1e-12)
    xs[43].fill(np.nan)
    xs[44] = xs[44] @ np.linalg.qr(rng.normal(size=(7, 7)))[0]
    changed = kd._teacher(xs, 43).reshape(36, 21)
    assert_allclose(changed @ changed.T, joined @ joined.T, atol=1e-12)


def test_already_matched_teacher_has_no_step():
    x = np.random.default_rng(39).normal(size=(7, 5, 4))
    for _, w, stats in kd.fit(x, align.mean_scores([x, x, x])):
        assert_array_equal(w, np.eye(4))
        assert stats["step"] == 0


@pytest.mark.parametrize("shape", [(3, 2), (2, 3, 4), (3, 1, 4), (3, 2, 0)])
def test_reject_mismatched_panels(shape):
    with pytest.raises(ValueError):
        kd.disagreement(np.ones((3, 2, 4)), np.ones(shape))


def test_replay_needs_only_training_photo_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(kd, "_PHOTO", (8, 3, 5))
    panels = {"balanced": (12, 8, 5), "five": (16, 5, 5)}
    monkeypatch.setattr(align, "_VALIDATION", panels)
    rng = np.random.default_rng(91)
    for name in ("metric/photo", "multiview/score-a0", "multiview/balanced"):
        (tmp_path / name).mkdir(parents=True)
    for seed in (42, 43, 44, 45):
        folder = f"seed-{seed}"
        if seed in (42, 43):
            graph = CompactHead(np.diag([1, 2, 3, 4, 5]), np.zeros(5))
            graph.save(tmp_path / "multiview/score-a0" / f"{seed}-full.npz")
        x = _unit(rng.normal(size=kd._PHOTO)).astype("f")
        np.savez(tmp_path / "metric/photo" / f"{folder}.npz", photo=x)
        (tmp_path / "graph_on/five" / folder).mkdir(parents=True)
        for panel, shape in panels.items():
            path = (
                f"multiview/balanced/{folder}.npz"
                if panel == "balanced"
                else f"graph_on/five/{folder}/A0.npz"
            )
            np.savez(tmp_path / path, val=_unit(rng.normal(size=shape)).astype("f"))
    out = tmp_path / "summary" / "validation.csv"
    kd.run(tmp_path, out)
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 28
    for row in rows:
        assert row["seed"] not in row["teachers"].split("+")
        assert row["width"] == ("15" if row["method"] == "teacher_mean" else "5")
        assert 0 <= float(row["log_tar"]) <= float(row["roc_1000"]) <= 1
        if row["method"] in ("raw", "graph", "teacher_mean"):
            assert not row["weighted_ratio"]
        else:
            assert float(row["step"]) == pytest.approx(0.1)
    with pytest.raises(FileExistsError):
        kd.run(tmp_path, out)
