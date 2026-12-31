"""Matched routed false accepts and the four prespecified panel comparisons."""

import numpy as np
import pytest

from face.studies.routing_replication import decisions, matched_accept


@pytest.mark.parametrize(
    "budget, expected",
    [
        (0, [[0, 0, 0, 0], [1, 0, 0, 0]]),
        (1, [[1, 0, 0, 0], [1, 1, 0, 0]]),
        (2, [[1, 0, 0, 0], [1, 1, 0, 0]]),
        (3, [[1, 1, 1, 0], [1, 1, 1, 0]]),
        (4, [[1, 1, 1, 1], [1, 1, 1, 1]]),
    ],
)
def test_routed_budget_and_first_excluded_ties(budget, expected):
    # First row sets the cutoff. The second contains genuine scores, including
    # an exact tie at 0.8. The other two rows must retain their direct decisions.
    score = np.array(
        [
            [0.95, 0.8, 0.8, 0.2],
            [1.0, 0.81, 0.8, -0.2],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    routed = np.zeros_like(score, dtype=bool)
    routed[:2] = True
    impostor = np.zeros_like(routed)
    impostor[::2] = True
    direct = np.zeros_like(routed)
    direct[0, 4 - budget :] = True
    direct[1:, 2:] = True
    fallback = direct[2:].copy()

    accepted = matched_accept(score, routed, direct, impostor)
    assert accepted.dtype == np.bool_
    np.testing.assert_array_equal(accepted[:2], expected)
    np.testing.assert_array_equal(accepted[2:], fallback)


@pytest.mark.parametrize("route_genuine", [False, True])
def test_no_routed_impostors_preserves_cosine(route_genuine):
    impostor = np.eye(3, dtype=bool)
    direct = np.triu(np.ones((3, 3), dtype=bool))
    routed = ~impostor & route_genuine
    expected = direct.copy()
    actual = matched_accept(np.ones((3, 3)), routed, direct, impostor)
    np.testing.assert_array_equal(actual, expected)


def panel_rows():
    for panel in range(1, 11):
        for pool in ("covered", "half", "external"):
            counts = {
                "covered": (49 if panel < 10 else 54, 48, 50),
                "half": (47 if panel < 10 else 51, 49 if panel < 10 else 50, 50),
                "external": (99, 99, 0),
            }[pool]
            for method, count in zip(("cosine", "centroid", "h3_sym"), counts, strict=True):
                yield {
                    "panel": panel,
                    "pool": pool,
                    "method": method,
                    "matched_true_accepts": count,
                    "genuine": 100,
                }


def test_four_paired_sign_tests_share_one_holm_family():
    records = list(panel_rows())
    np.random.default_rng(5703).shuffle(records)
    rows = decisions(records)
    # Two equal p-values must retain the larger running adjusted value.
    expected = {
        ("covered", "cosine"): (0.005, 9, 1, 0, 11, 22),
        ("covered", "centroid"): (0.020, 10, 0, 0, 1, 4),
        ("half", "cosine"): (0.026, 9, 1, 0, 11, 22),
        ("half", "centroid"): (0.009, 9, 0, 1, 2, 6),
    }
    assert len(rows) == 4
    for row in rows:
        mean, wins, losses, ties, raw, adjusted = expected.pop((row["pool"], row["control"]))
        assert row["mean"] == pytest.approx(mean)
        assert (row["positive"], row["negative"], row["ties"]) == (wins, losses, ties)
        assert row["p"] == raw / 1024
        assert row["holm"] == adjusted / 1024


@pytest.mark.parametrize("duplicate", [False, True])
def test_incomplete_or_duplicate_panel_is_rejected(duplicate):
    records = list(panel_rows())
    if duplicate:
        records.append(records[0].copy())
    else:
        records.pop(0)
    with pytest.raises(ValueError, match="panel"):
        decisions(records)


def test_tied_or_reversed_panels_give_no_evidence_for_h3():
    records = list(panel_rows())
    for row in records:
        row["matched_true_accepts"] = 51 if row["method"] == "centroid" else 50
    for row in decisions(records):
        assert row["ties"] == (10 if row["control"] == "cosine" else 0)
        assert row["positive"] == 0
        assert row["p"] == row["holm"] == 1
