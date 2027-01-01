"""Owner-disjoint LFW diagnostics with synthetic unit vectors only."""

from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis import compact_diagnostic as diag
from face.reviews.teacher_study.analysis.cfp import unit
from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.reviews.teacher_study.analysis.compact_teacher import (
    moments,
    solve,
    whitening,
)


def _groups():
    rng = np.random.default_rng(67)
    return [unit(rng.normal(size=(n, m, 10))) for n, m in ((9, 2), (10, 3), (11, 4))]


def _reference(held, head=None):
    rows = []
    owner = 0
    for group in held:
        for person in group:
            for x in person:
                y = x if head is None else head.encode(x)
                rows.append((owner, unit(y.astype(float))))
            owner += 1
    true, false = [], []
    for (i, x), (j, y) in combinations(rows, 2):
        (true if i == j else false).append(x @ y)
    return len(true), len(false), np.mean(true), np.sqrt(np.mean(np.square(false)))


def test_seeded_folds_partition_people_and_keep_all_their_images_together():
    groups = _groups()
    rng = np.random.default_rng(9300)
    expected = [np.array_split(rng.permutation(len(g)), 4) for g in groups]
    for fold, (train, held) in enumerate(diag.folds(groups)):
        for i, group in enumerate(groups):
            idx = expected[i][fold]
            assert_array_equal(held[i], group[idx])
            assert_array_equal(train[i], np.delete(group, idx, axis=0))


def test_fold_metrics_and_projections_match_independent_pair_enumeration():
    groups = _groups()
    widths = (3, 6)
    rows = list(diag.diagnostic(groups, "toy", widths))
    assert len(rows) == 4 * (1 + 8 * len(widths))
    for fold, (train, held) in enumerate(diag.folds(groups)):
        block = [r for r in rows if r["fold"] == fold]
        assert sum(r["method"] == "raw" for r in block) == 1
        fit = moments(train)
        for row in block:
            assert row["train_owners"] + row["held_owners"] == 30
            assert row["images"] == sum(len(g) * g.shape[1] for g in held)
            assert_allclose(row["rank"], fit.rank)
            head = None
            if row["method"] != "raw":
                name, label = row["method"].rsplit("_", 1)
                k = row["k"]
                strength = max(0, 1 - k / fit.rank) if label == "rank" else 0
                assert_allclose(row["strength"], strength)
                matrix = solve(fit.graphs[name], whitening(fit.total, strength), k)
                head = CompactHead(matrix, np.zeros(10))
            genuine, impostors, mean, rms = _reference(held, head)
            assert (row["genuine"], row["impostors"]) == (genuine, impostors)
            assert_allclose(row["mean_genuine"], mean, atol=1e-7)
            assert_allclose(row["impostor_rms"], rms, atol=1e-7)


def test_impostor_rms_includes_negative_cosines_and_cross_group_pairs():
    x, y = np.eye(2)
    row = diag.measure([x, x, -x, y, y], np.array([0, 0, 1, 1, 1]))
    assert row["genuine"] == 4 and row["impostors"] == 6
    assert_allclose(row["mean_genuine"], 0.5)
    assert_allclose(row["impostor_rms"], np.sqrt(2 / 6))
    with pytest.raises(ValueError, match="both"):
        diag.measure([x, y], np.array([0, 0]))
