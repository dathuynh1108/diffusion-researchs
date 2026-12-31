import numpy as np
import pytest

from face.studies.pose_fei_graph import (
    GALLERIES,
    SEED,
    cutoff,
    measure,
    panel_scores,
    summarize,
)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_fei_endpoints_and_labeled_means():
    z = unit(np.random.default_rng(801).normal(size=(40, 13, 16)))
    probes = np.vstack([z[:, 0], z[:, 9]])
    for gallery in GALLERIES.values():
        assert not {1, 10, 11}.intersection(gallery)
        result = panel_scores(z, gallery)
        np.testing.assert_allclose(result["cosine"], probes @ z[:, 10].T)
        for method, positions in (
            ("prototype2", gallery),
            ("prototype3", (*gallery, 11)),
        ):
            center = unit(z[:, np.array(positions) - 1].mean(1))
            np.testing.assert_allclose(result[method], probes @ center.T, atol=1e-12)
    with pytest.raises(ValueError, match="disjoint"):
        panel_scores(z, (10, 11))


def test_fold_threshold_is_learned_from_other_groups_and_transferred_unchanged():
    z = unit(np.random.default_rng(13).normal(size=(200, 13, 16)))
    rows = measure(z)
    assert len(rows) == 315 and len(list(summarize(rows))) == 63
    assert all(r["train_false_accepts"] <= 124 for r in rows)
    assert all(r["genuine"] == 80 and r["impostors"] == 3120 for r in rows)
    groups = np.random.default_rng(SEED).permutation(200).reshape(5, 40)
    negatives = []
    for ids in groups[1:]:
        values = panel_scores(z[ids], (3, 8))["sym_a0"]
        negatives.extend(values[~np.tile(np.eye(40, dtype=bool), (2, 1))])
    expected = np.nextafter(sorted(negatives, reverse=True)[124], np.inf)
    chosen = [
        r
        for r in rows
        if r["method"] == "sym_a0" and r["fold"] == 1 and r["calibration"] == "intermediate"
    ]
    assert len(chosen) == 3
    assert all(r["threshold"] == expected for r in chosen)
    with pytest.raises(ValueError, match="duplicate"):
        list(summarize(rows[:-1]))


def test_cutoff_rejects_all_ties_at_first_excluded_score():
    values = np.arange(300, dtype=float)
    values[296:299] = 296
    assert (values >= cutoff(values)).sum() == 1
