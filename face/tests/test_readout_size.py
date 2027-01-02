import numpy as np
import pytest

from face.studies import readout_size as study
from face.studies.quality_alignment import _unit


def test_subsets_are_nested_and_reset_for_each_seed():
    fit = np.arange(101, 150)
    first = list(study.subsets(fit))
    second = list(study.subsets(fit))
    rng = np.random.default_rng(9212)
    assert len(first) == len(second) == 24
    for repeat in range(8):
        order = rng.permutation(fit)
        for i, size in enumerate((8, 16, 32)):
            index = 3 * repeat + i
            assert first[index][:2] == (repeat, size)
            np.testing.assert_array_equal(first[index][2], order[:size])
            np.testing.assert_array_equal(second[index][2], order[:size])
    with pytest.raises(ValueError):
        list(study.subsets(fit[:31]))


@pytest.mark.parametrize("views", [4, 10])
def test_scores_use_one_development_gram_and_fixed_validation(monkeypatch, views):
    rng = np.random.default_rng(134)
    x = rng.normal(size=(16, 3, views, 5, 2))
    y = x.reshape(16, 3, views, 10) @ rng.normal(size=(10, 5))
    fit, val = np.arange(10), np.arange(10, 16)
    data = study.readout.Inputs.build(x, y)
    monkeypatch.setattr(study, "SIZES", (8,))
    monkeypatch.setattr(study, "REPEATS", 2)
    monkeypatch.setattr(
        study.readout_budget, "development", lambda *_: ((x, y), (fit, val))
    )
    built = []

    def build(maps, affine):
        assert maps is x and affine is y
        built.append(True)
        return data

    monkeypatch.setattr(study.readout.Inputs, "build", staticmethod(build))
    rows = list(study.scores(None, "pgu" if views == 4 else "muct", 42))
    assert built == [True]
    assert len(rows) == 10
    for repeat, size, subset in study.subsets(fit):
        block = data.block(subset, val)
        for r in rows[repeat * 5 : (repeat + 1) * 5]:
            assert (r["repeat"], r["size"], r["ridge"], r["strength"]) == (
                repeat,
                size,
                4,
                30,
            )
            model, residual, _ = block.adapt(r["method"], ridge=4)
            z = _unit(residual @ model.matrix(30))
            a, b = np.split(z, 2, axis=1)
            pairs = np.einsum("iad,jbd->ijab", a, b).reshape(len(val), len(val), -1)
            area, _, _ = study.ct.calibrate(pairs)
            assert r["log_tar"] == pytest.approx(area)


def test_average_seeds_before_ranges_and_wins():
    rows = []
    first_seed = [0.0] * 3 + [0.125] * 2 + [0.5] * 3
    for repeat in range(8):
        for i, seed in enumerate(study.image_train.SEEDS):
            for size in study.SIZES:
                for method in study.METHODS:
                    # Three positive seeds can tie or lose in the paired average.
                    value = 0.5
                    if method == "spatial":
                        value = first_seed[repeat] if i == 0 else 0.625
                    rows.append(
                        {
                            "panel": "fei",
                            "repeat": repeat,
                            "seed": seed,
                            "size": size,
                            "method": method,
                            "log_tar": value,
                        }
                    )
    result = list(study.summary("fei", rows[::-1]))
    assert len(result) == 12
    for r in result:
        assert r["wins"] == 3
        assert r["delta_min"] == -0.03125
        assert r["delta_max"] == 0.09375
        assert r["delta_mean"] == pytest.approx((3 * -0.03125 + 3 * 0.09375) / 8)
    with pytest.raises(ValueError, match="Missing"):
        list(study.summary("fei", rows[:-1]))
    with pytest.raises(ValueError, match="repeated"):
        list(study.summary("fei", rows + rows[:1]))
