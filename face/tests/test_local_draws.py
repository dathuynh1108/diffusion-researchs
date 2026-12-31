"""Synthetic sampling and exhaustive decision checks for repeated enrollment."""

import numpy as np
import torch

from face.studies.local_draws import cohort, contrast, enrollments, measure, summary


def test_eligibility_and_probe_policies_use_only_valid_offsets():
    x = np.zeros((5, 2, 8, 2))
    x[:, 0, :2] = [[0.5, -0.1], [0.7, 0.2]]
    x[:, 1, :4] = [[0.49, 0.9], [0.7, -0.1], [0.5, -0.6], [0.8, 0.03]]
    x[0, 0, 0, 0] = 0
    x[1, 0, 0, 1] = 0.2
    x[2, 1] = 0
    x[4, 1, 2:] = 0
    valid, probes = cohort(x)
    assert valid.tolist() == [False, False, False, True, True]
    assert {k: v.tolist() for k, v in probes.items()} == {
        "turned": [2, 1],
        "front": [3, 1],
        "first": [1, 1],
    }


def test_draws_are_nested_and_confidence_pairs_match_for_each_person():
    rng = np.random.default_rng(804)
    x = rng.uniform(size=(41, 8, 2))
    x[..., 0] = 0.5 + 0.5 * x[..., 0]
    x[0, 2:, 0] = 0
    x[1, 3:, 0] = 0
    x[2, :, 1] = [1, 1, 0, 1, 1, 1, 1, 1]
    draws = {(d, name): ix for d, name, ix in enrollments(x)}
    assert len(draws) == 62
    full = draws[0, "span8"]
    assert full[2].tolist() == [2, 7]

    def spread(indices):
        return np.ptp(np.take_along_axis(x[..., 1], indices, axis=1), axis=1)

    def bins(indices):
        return np.sort(np.floor(np.take_along_axis(x[..., 0], indices, axis=1) * 20), axis=1)

    for d, name, ix in enrollments(x):
        np.testing.assert_array_equal(ix, draws[d, name])
        assert np.all(ix[:, 0] != ix[:, 1])
        assert np.all(np.take_along_axis(x[..., 0], ix, axis=1) >= 0.5)
        if name == "span4":
            assert np.all(spread(draws[d, "random2"]) <= spread(ix))
            assert np.all(spread(ix) <= spread(full))
            np.testing.assert_array_equal(ix[:2], full[:2])
        elif name == "confidence2":
            np.testing.assert_array_equal(bins(full), bins(ix))


def test_exact_tail_with_unequal_scores_and_boundary_ties():
    x = torch.eye(5, dtype=torch.float64)
    y = torch.tensor(
        [[9, 7, 4, 1, 2], [5, 6, 8, 4, 3], [4, 7, 5, 3, 2], [1, 2, 3, 4, 5], [4, 1, 2, 4, 6]],
        dtype=torch.float64,
    )
    observed = measure(x, y, denominators=(10, 5, 10000))
    impostor = np.sort(y.numpy()[~np.eye(5, dtype=bool)])[::-1]
    for d, row in observed.items():
        boundary = impostor[len(impostor) // d]
        assert row["cut"] == boundary
        assert row["fa"] == (impostor > boundary).sum()
        np.testing.assert_array_equal(row["mask"], y.numpy().diagonal() > boundary)
    assert observed[10]["fa"] == 1


def test_contrasts_retain_gains_and_harms_across_repeated_trials():
    def result(hits):
        return {"mask": np.array(hits, dtype=bool), "fa": 1, "cut": 0.3, "rank1_hits": 3}

    base = result([1, 1, 1, 0])
    control = result([1, 0, 0, 1])
    delta = contrast(base, control)
    assert (delta["gain"], delta["harm"], delta["net"]) == (2, 1, 1)
    rows = [
        dict(model="mbf", probe="turned", control="random2", target_far=1e-4, **contrast(base, r))
        for r in (control, base, result([1, 1, 1, 1]))
    ]
    [stats] = summary(rows)
    assert stats["positive"] == stats["negative"] == stats["zero"] == 1
    assert stats["mean_net"] == 0
