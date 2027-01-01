"""Compare every altered and unaltered row with a direct FP64 graph."""

import numpy as np
import pytest

from face.studies import image_bound
from face.studies import image_single_photo as study


def test_anchors_and_peers_on_the_same_graph():
    seen, fresh = np.random.default_rng(55).normal(size=(2, 3, 4, 13))
    result = study.evaluate(seen, fresh)
    for owner in range(3):
        for slot in range(4):
            others = [v for v in range(4) if v != slot]
            for cell, replace, read in (
                (0, [], [slot]),
                (1, [slot], [slot]),
                (2, [slot], others),
                (3, others, others),
                (4, others, [slot]),
                (5, list(range(4)), [slot]),
            ):
                x = seen.copy()
                x[owner, replace] = fresh[owner, replace]
                ref = image_bound.bounds(x)[4]
                for j, key in enumerate(("conditional_kl", "stay_kl", "m")):
                    assert result[cell, j, owner, slot] == pytest.approx(
                        ref[key][owner, read].mean().item()
                    )
    rows = list(study.summarize(result[:, :, None]))
    for row in rows:
        assert row["delta"] == pytest.approx(row["kl4"] - rows[0]["kl4"])
        assert row["observations"] == 12
    assert rows[0]["positive_batches"] == 0
    assert rows[2]["cell"] == "one_retained"


def test_matched_reference_uses_other_seven():
    values = np.zeros((6, 3, 1, 1, 8))
    values[0, 0, 0, 0] = [1, 1, 1, 1, 1, 1, 1, 8]
    values[2, 0, 0, 0] = [2, 2, 2, 2, 2, 2, 2, 1]
    rows = list(study.summarize(values))
    assert rows[2]["median_delta"] == 0
    assert rows[2]["delta"] == 0
    with pytest.raises(ValueError):
        study.evaluate(values, values[1:])
