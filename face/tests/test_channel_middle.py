"""Replay grouping, transferred cuts and paired owner draws on synthetic arrays."""

import numpy as np
import pytest

from face.studies import channel_middle as middle
from face.studies import channel_transfer, image_verify


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.mark.parametrize("count", [4, 199])
def test_ten_slot_stream_repacked_without_padding_or_reordering(monkeypatch, count):
    pixels = np.arange(count * 5).reshape(count, 5, 1)

    def stream(model, packed, device):
        assert packed.shape == ((count + 1) // 2, 10, 1)
        return {"z": packed * 2, "u11": packed + 10}

    monkeypatch.setattr(middle.transfer_features, "_stream", stream)
    arrays = middle._stream(None, pixels, "cpu")
    np.testing.assert_array_equal(arrays["z"], 2 * pixels)
    np.testing.assert_array_equal(arrays["u11"], pixels + 10)


def test_scores_and_bootstrap_match_dense_expansion():
    rng = np.random.default_rng(9203)
    n = 17
    endpoints = _unit(rng.normal(size=(n, 10, 16)))
    extra = _unit(rng.normal(size=(n, 5, 16)))
    cuts = (0.37, 0.56)
    weights = image_verify._draws(10, n, 15, 7903, 5)[1]
    for name, scores in middle._groups(endpoints, extra):
        cols = [
            (i, j) for i in range(10) for j in range(5) if name == "all" or i % 5 == j
        ]
        expected = np.stack([endpoints[:, i] @ extra[:, j].T for i, j in cols], axis=2)
        np.testing.assert_allclose(scores, expected, atol=1e-14)
        values = channel_transfer.measure(scores, weights, *cuts)
        for r, w in enumerate(weights):
            ids = np.repeat(np.arange(n), w)
            pos = expected[ids, ids].ravel()
            left, right = np.where(ids[:, None] != ids[None, :])
            neg = np.sort(expected[ids[left], ids[right]].ravel())
            rank = len(neg) - np.searchsorted(neg, pos, side="left")
            ref = {
                "log_tar": -np.log10(np.clip(1000 * rank / len(neg), 0.1, 1)).mean(),
                "roc": np.mean(pos > neg[-1 - len(neg) // 1000]),
                "tar": np.mean(pos > cuts[0]),
                "fmr": np.mean(neg > cuts[0]),
                "tar_strict": np.mean(pos > cuts[1]),
                "fmr_strict": np.mean(neg > cuts[1]),
            }
            for i, measure in enumerate(channel_transfer.MEASURES):
                assert values[i, r] == pytest.approx(ref[measure])


def test_fixed_main_cuts_and_fit_isolated_from_held_people(monkeypatch):
    rng = np.random.default_rng(33)
    z = _unit(rng.normal(size=(276, 3, 10, 9)))
    u = rng.normal(size=z.shape)
    train, val, test = channel_transfer.split("muct")
    z[test] = u[test] = np.nan
    model = channel_transfer.fit(z[train], u[train], "channel")
    out = model.encode(z[val, 0], u[val, 0], 100)
    scores = channel_transfer.pairs(out, np.ones((5, 5), dtype=bool))
    area, cut, strict = channel_transfer.calibrate(scores)
    stored = {"log_tar": area, "cut": cut, "strict": strict}

    def selection(path, **filters):
        assert path.name == "selection.csv"
        assert filters == {
            "held": "all",
            "method": "channel",
            "seed": 42,
            "strength": 100,
            "selected": 1,
        }
        return stored

    monkeypatch.setattr(middle, "_record", selection)
    recovered, cuts = middle._locked(z, u, 42, "channel")
    np.testing.assert_allclose(recovered.B, model.B)
    assert cuts == (cut, strict)
    stored["cut"] += 0.01
    with pytest.raises(AssertionError):
        middle._locked(z, u, 42, "channel")


def test_intervals_average_the_same_draw_across_seeds_before_percentiles():
    rng = np.random.default_rng(989)
    draws = {
        (group, method): {
            seed: rng.normal(size=(len(channel_transfer.MEASURES), 111))
            for seed in seeds
        }
        for group in ("all", "same")
        for method, seeds in (
            ("matched", range(42, 46)),
            ("channel", range(45, 41, -1)),
        )
    }
    points, effects = middle._summaries(draws)
    assert len(points) == 4
    for row in effects:
        group = row["group"]
        delta = np.stack(
            [
                draws[group, "channel"][s] - draws[group, "matched"][s]
                for s in range(42, 46)
            ]
        )
        assert row["positive_seeds"] == (delta[:, 0, 0] > 0).sum()
        for key, values in zip(channel_transfer.MEASURES, delta.mean(0), strict=True):
            assert row[key] == pytest.approx(values[0])
            np.testing.assert_allclose(
                [row[key + "_low"], row[key + "_high"]],
                np.quantile(values[1:], (0.025, 0.975)),
            )
    del draws["same", "channel"][43]
    with pytest.raises(ValueError, match="paired"):
        middle._summaries(draws)
