import numpy as np
import pytest

from face.studies import image_bound
from face.studies import image_photo_swap as study


def test_focal_rows_are_recomputed_after_block_substitution():
    a, b = np.random.default_rng(7814).normal(size=(2, 2, 3, 4, 12))
    values = study.paired(a, b)
    assert values.shape == (4, 3, 2, 3, 4)
    for i, (own, others) in enumerate(((a, a), (b, a), (a, b), (b, b))):
        for batch in range(len(a)):
            for person in range(3):
                x = others[batch].copy()
                x[person] = own[batch, person]
                part = image_bound.bounds(x)[4]
                for j, key in enumerate(study.METRICS):
                    np.testing.assert_allclose(
                        values[i, j, batch, person], part[key][person]
                    )
    rows = list(study.summarize(values))
    assert rows[2]["cell"] == "others"
    assert rows[1]["kl4"] == pytest.approx(values[1, 0].mean())
    assert rows[2]["median_kl4"] == pytest.approx(np.median(values[2, 0]))
    assert rows[0]["anchors"] == 24 and rows[0]["greater_than_seen"] == 0


def test_no_effect_of_identical_substitution():
    x = np.random.default_rng(42).normal(size=(3, 3, 4, 7))
    values = study.paired(x, x)
    assert np.all(values == values[0])
    with pytest.raises(ValueError):
        study.paired(x, x[:1])
