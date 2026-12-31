"""Small synthetic enrollment checks for owner, accidental donor and other labels."""

import numpy as np
import pytest

from face.studies import axis_mix as mix
from face.studies.pose_templates import unit


def test_one_photo_reassigned_per_template_without_loss_or_reuse():
    photos = np.arange(22).reshape(11, 2, 1)
    shuffled, donor = mix.shuffle(photos, 21)
    np.testing.assert_array_equal(np.sort(shuffled.ravel()), photos.ravel())
    assert np.all(donor != np.arange(len(photos)))
    assert np.all((shuffled == photos).sum(axis=1) == 1)
    assert np.array_equal(shuffled[shuffled != photos] // 2, donor)
    np.testing.assert_array_equal(mix.shuffle(photos, 21)[0], shuffled)


def test_counts_match_explicit_nested_loops_and_changing_blocks():
    rng = np.random.default_rng(19)
    clean = unit(rng.normal(size=(9, 2, 17)))
    probes = unit(rng.normal(size=(4, 9, 17)))
    mixed, donor = mix.shuffle(clean, 61)
    cuts = dict(zip(mix.METHODS, (0.1, 0.08, 0.09), strict=True))
    counts = mix.count(clean, mixed, donor, probes, cuts, block=4)
    np.testing.assert_array_equal(counts, mix.count(clean, mixed, donor, probes, cuts, block=1))
    expected = np.zeros_like(counts)
    for i in range(len(clean)):
        for j in range(len(clean)):
            group = 0 if i == j else (1 if j == donor[i] else 2)
            for probe in probes[:, j]:
                decisions = []
                for a, b in (clean[i], mixed[i]):
                    m = probe @ unit(a + b)
                    adjusted = m - 0.1 * (a @ b)
                    scores = np.array([m, adjusted, adjusted + (probe @ unit(a - b)) ** 2])
                    decisions.append(scores > list(cuts.values()))
                before, after = decisions
                expected[:, i, group] += np.stack((before, after, before & after), axis=1)
    np.testing.assert_array_equal(counts, expected)
    for method, role, accepted, rate in mix.selected_rates(mixed, donor, probes, cuts):
        assert accepted == counts[mix.METHODS.index(method), :, mix.ROLES.index(role), 1].sum()
        assert rate == accepted / 36


def test_strict_cut_and_weighted_prevalence_with_one_donor_per_template():
    cuts = dict.fromkeys(mix.METHODS, 0.5)
    assert not any(mix.hits(np.array([0.5]), np.array([0]), np.array([0]), cuts).values())
    # Four templates, one probe each. Mixed templates accept every donor and no others.
    counts = np.zeros((3, 4, 3, 3), dtype=int)
    counts[:, :, 0, 0] = 1
    counts[:, :, 1, 1] = 1
    rows = list(mix.summarize(counts, 1, cuts))
    for row in mix.mixture(rows, 0.01):
        assert row["owner_tar"] == 0.99
        assert row["far"] == pytest.approx(0.01 / 3)
        assert row["mixed_unrelated_per_million"] == pytest.approx(0, abs=1e-10)
    with pytest.raises(ValueError, match="prevalence"):
        list(mix.mixture(rows, 1.01))


def test_joint_acceptance_requires_both_people_on_the_same_template():
    counts = np.zeros((3, 4, 3, 3), dtype=int)
    counts[:, :, 0, 1] = [0, 8, 4, 8]
    counts[:, :, 1, 1] = [8, 8, 7, 0]
    rows = list(mix.joint(counts, 8))
    assert all(row["clean_both"] == 0 for row in rows)
    assert [row["mixed_both"] for row in rows[:3]] == [2, 2, 1]
