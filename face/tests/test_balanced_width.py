"""Checks for the same-pair full-width diagnostic."""

import numpy as np

from face.studies import balanced_width as width
from face.studies import image_train


def test_decisions_preserve_both_directions_and_identical_pairs():
    before = np.zeros((4, 2, 28), dtype=bool)
    after = before.copy()
    inside, outside = (np.flatnonzero(m)[0] for m in (width.bs.SAME, ~width.bs.SAME))
    before[:, 0, inside] = True
    after[:, 0, outside] = True
    before[:, 1, inside] = after[:, 1, inside] = True
    rows = list(width._decisions("panel", {"full": before, "graph": after}))
    assert len(rows) == 3 * len(image_train.SEEDS)
    for row in rows:
        assert row["lost"] == int(row["stratum"] != "cross")
        assert row["gained"] == int(row["stratum"] != "same")
        assert row["both_accept"] == row["lost"]
        assert row["pairs"] == sum(
            row[k] for k in ("both_accept", "lost", "gained", "both_reject")
        )


def test_contrasts_average_seeds_before_intervals():
    results = {m: np.zeros((4, 3)) for pair in width.PAIRS for m in pair}
    results["full"] = np.array([[0.8, 0.5, 0.7], [0.4, 0.7, 0.5]] * 2)
    results["graph"][:] = 0.7
    rows = list(width._compare("panel", results))
    (r,) = (r for r in rows if (r["left"], r["right"]) == ("graph", "full"))
    assert r["positive"] == 2
    np.testing.assert_allclose([r[k] for k in ("log_delta", "lo", "hi")], 0.1)
