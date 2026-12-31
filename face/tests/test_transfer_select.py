"""Synthetic CPU checks for disjoint-support triple selection."""

import numpy as np
import pytest
import torch

from face.studies import connectivity, path_audit, topology_check
from face.studies.transfer_select import selection


@pytest.fixture(scope="module")
def views():
    g = torch.Generator().manual_seed(650)
    z = torch.randn(16, 24, 512, generator=g, dtype=torch.float64)
    z += 0.4 * torch.randn(16, 1, 512, generator=g, dtype=z.dtype)
    return torch.nn.functional.normalize(z, dim=-1)


def test_all_selectors_against_existing_scores(views):
    selected, stats = selection(views, seed=55)
    q, *support = [v.reshape(128, -1).numpy() for v in views.split(8, dim=1)]
    direct = q @ q.T
    ids = np.arange(128) // 8
    candidates = []
    for identity in range(16):
        trials = []
        for i in np.flatnonzero(ids == identity):
            p = min((k for k in range(128) if ids[k] == identity and k != i), key=direct[i].take)
            n = max(np.flatnonzero(ids != identity), key=direct[i].take)
            trials.append((i, p, n))
        trials.sort(key=lambda t: direct[t[0], t[1]] - direct[t[0], t[2]])
        candidates.append(trials[:4])
    triples = np.array(candidates)
    np.testing.assert_array_equal(selected["hard"], triples[:, :2].reshape(32, 3))

    scores = []
    for r, seed in zip(support, np.random.SeedSequence(55).spawn(3)[1:], strict=True):
        paths, _ = path_audit.scores(q, r)
        h, _ = connectivity.reference_scores(q, r, seed)
        balanced, _ = topology_check.compare(q, r, seed)
        means = r.reshape(16, 8, -1).mean(1)
        prototype = means / np.linalg.norm(means, axis=1)[:, None]
        scores.append(
            {
                "centroid": h["weighted_centroid"],
                "h2": h["h2"],
                "h3": h["h3"],
                "h3_sym": paths["h3_sym"],
                "h4": paths["h4_unit"],
                "rewired": balanced["balanced_h3"],
                "prototype": q @ prototype[ids].T,
            }
        )
    assert set(selected) == set(scores[0]) | {"uniform", "hard"}
    a, p, n = triples.transpose(2, 0, 1)
    for method in scores[0]:
        margins = [s[method][a, p] - s[method][a, n] for s in scores]
        lower = np.minimum(*margins)
        ix = np.argsort(-lower, axis=1)[:, :2]
        expected = triples[np.arange(16)[:, None], ix].reshape(32, 3)
        np.testing.assert_array_equal(selected[method], expected)
        assert stats[method + "_both_correct"] == (lower > 0).mean()
    for method, selected_rows in selected.items():
        assert selected_rows.shape == (32, 3)
        assert selected_rows.dtype == torch.long and selected_rows.device.type == "cpu"
        anchors = selected_rows[:, 0].tolist()
        assert len(set(anchors)) == 32 and set(anchors) <= set(a.ravel())
        np.testing.assert_array_equal(np.array(anchors) // 8, np.repeat(np.arange(16), 2))
        for control in ("centroid", "hard"):
            overlap = set(anchors).intersection(selected[control][:, 0].tolist())
            assert stats[f"{method}_overlap_{control}"] == len(overlap) / 32
    assert all(isinstance(x, float) and np.isfinite(x) for x in stats.values())
    assert stats["rewired_strength_error"] < 1e-8


def test_reproducibility_and_support_isolation(views):
    picks, stats = selection(views)
    repeat, repeated_stats = selection(views.clone().requires_grad_())
    assert stats == repeated_stats
    assert all(torch.equal(picks[k], repeat[k]) for k in picks)
    endpoints, first, second = views.split(8, 1)
    swapped, _ = selection(torch.cat((endpoints, second, first), dim=1))
    # Rewiring draws its own random topology per support slot.
    assert all(torch.equal(picks[k], swapped[k]) for k in picks if k != "rewired")
    other, _ = selection(views, seed=103)
    assert not torch.equal(picks["uniform"], other["uniform"])
    assert all(torch.equal(picks[k], other[k]) for k in picks if k not in {"rewired", "uniform"})


def test_ties_and_bad_inputs():
    z = torch.zeros(16, 24, 512)
    z[..., 0] = 1
    chosen, stats = selection(z)
    assert chosen["hard"][:2].tolist() == [[0, 1, 8], [1, 0, 8]]
    assert stats["prototype_both_correct"] == 0
    with pytest.raises(ValueError, match="shape"):
        selection(z[:, :-1])
    z[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        selection(z)
