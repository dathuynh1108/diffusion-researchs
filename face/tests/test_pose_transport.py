"""Synthetic cross-fitting and leakage checks. No CFP data required."""

import numpy as np
import pytest

from face.studies import pose_transport as pt


def _sample(uneven=False):
    groups, count = [], 0
    for fold in range(10):
        people = []
        for _ in range(4 + int(uneven and fold == 0)):
            f = np.arange(9 * count, 9 * count + 6)
            p = np.arange(9 * count + 6, 9 * count + 9)
            people.append((f, p))
            count += 1
        groups.append(people)
    rng = np.random.default_rng(918)
    z = rng.standard_normal((count * 9, 512))
    return z / np.linalg.norm(z, axis=1, keepdims=True), groups


def test_recovers_shared_pose_law_without_borrowing_held_out_people():
    z, groups = _sample()
    # Four frontal types each have their own orthogonal shift. The last term
    # represents identity, preserved in both poses and unique to one person.
    z.fill(0)
    for fold, people in enumerate(groups):
        for kind, (f, p) in enumerate(people):
            z[f, kind] = 0.8
            z[p, 4 + kind] = 0.8
            z[np.r_[f, p], 8 + 4 * fold + kind] = 0.6
    rows = pt.measure(z, groups)
    assert len(rows) == 60
    summary = {r["method"]: r for r in pt.summarize(rows)}
    assert set(summary) == set(pt.METHODS)
    for method in ("neighbors", "replicate"):
        result = summary[method]
        assert result["shift_mse"] == pytest.approx(0)
        assert result["residual_match"] == pytest.approx(1)
        assert result["residual_impostor"] == pytest.approx(-1 / 3)
        assert result["residual_rank1"] == 1
        assert result["probe_match"] == pytest.approx(1)
    assert summary["shuffled"]["shift_mse"] > 0.1
    assert summary["radial"]["shift_mse"] > 0.1
    assert summary["mean"]["residual_match"] is None
    assert summary["raw"]["shift_cosine"] is None


def test_target_and_probe_roles_are_separate():
    z, groups = _sample()

    def first(x):
        return {r["method"]: r for r in pt.measure(x, groups) if r["fold"] == 1}

    start = first(z)
    target, probes = z.copy(), z.copy()
    for f, p in groups[0]:
        target[np.r_[f[:4], p[:2]]] *= -1
        probes[p[2]] *= -1
    relabeled = first(target)
    reversed_probes = first(probes)
    for name, row in start.items():
        assert row["probe_match"] == pytest.approx(-reversed_probes[name]["probe_match"])
        for key in row:
            if key.startswith("probe_"):
                if name != "replicate":
                    assert relabeled[name][key] == row[key]
            else:
                assert reversed_probes[name][key] == row[key]
        if name != "replicate":
            assert relabeled[name]["shift_norm"] == row["shift_norm"]
    assert relabeled["replicate"]["probe_match"] != start["replicate"]["probe_match"]
    assert relabeled["neighbors"]["residual_match"] != start["neighbors"]["residual_match"]


def test_replicate_directions_use_disjoint_frontal_references():
    z, groups = _sample()
    rows = pt.measure(z, groups)
    repeat = next(r for r in rows if r["fold"] == 1 and r["method"] == "replicate")
    mean = np.mean(
        [z[p[:2]].mean(0) - z[f[:4]].mean(0) for group in groups[1:] for f, p in group],
        axis=0,
    )
    similarities = []
    for f, p in groups[0]:
        a = z[p[0]] - z[f[:2]].mean(0) - mean
        b = z[p[1]] - z[f[2:4]].mean(0) - mean
        similarities.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert repeat["residual_match"] == pytest.approx(np.mean(similarities))


def test_weighted_summary_and_tied_ranking():
    z, groups = _sample(uneven=True)
    rows = pt.measure(z, groups)
    assert rows == pt.measure(z, groups)
    raw = next(r for r in pt.summarize(rows) if r["method"] == "raw")
    reference = [z[p[2]] @ z[f[5]] for group in groups for f, p in group]
    assert raw["people"] == len(reference)
    assert raw["probe_match"] == pytest.approx(np.mean(reference))
    tied = pt._comparison(np.ones((4, 3)), np.ones((4, 3)), "probe")
    assert tied["probe_rank1"] == 0.25 and tied["probe_margin"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        pt.summarize(rows[:-1] + rows[:1])


@pytest.mark.parametrize("bad", ["repeated", "short", "overlap", "bounds", "norm"])
def test_reject_bad_inputs(bad):
    z, groups = _sample()
    f, p = groups[0][0]
    if bad == "repeated":
        f[2] = f[1]
    elif bad == "short":
        groups[0][0] = (f[:5], p)
    elif bad == "overlap":
        groups[2][1][1][0] = f[0]
    elif bad == "bounds":
        p[0] = len(z)
    else:
        z[0, 3] = np.nan
    with pytest.raises(ValueError):
        pt.measure(z, groups)
