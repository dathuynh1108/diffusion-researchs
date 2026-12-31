"""Analytic and brute-force checks for post-hoc diffusion diagnostics."""

import numpy as np
import pytest
import torch

from face.experiments import resolve
from face.graph import log_affinity, teacher_transition
from face.long_study import config
from face.losses import auxiliary
from face.metrics import _roc
from face.studies.attribution import controls
from face.studies.attribution_time import match
from face.studies.eer_attribution import eer_draws
from face.studies.index_blocks import group_rates
from face.studies.paired_test import _scores, _split


def test_mass_decomposition_exact_in_value_and_gradient(tmp_path):
    z = torch.randn(24, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    z.requires_grad_()
    y = torch.arange(4).repeat_interleave(6)
    cfg = config(tmp_path)
    _, mixing, returns, stats = controls(z, y)
    one, multi = [auxiliary(z, y, resolve(cfg, m, 42)["graph"])[0] for m in ("A2", "A3")]
    total = 2.5 * one + mixing + returns
    assert returns.item() < 0
    assert stats["a7_tv_degree"] > 0
    torch.testing.assert_close(total, multi)
    torch.testing.assert_close(torch.autograd.grad(total, z)[0], torch.autograd.grad(multi, z)[0])


def test_positive_degree_limit_and_uniform_case():
    z = torch.randn(12, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(85))
    y = torch.arange(2).repeat_interleave(6)
    same = y[:, None] == y[None, :]
    kernel = log_affinity(z, 0.25)
    degree = (kernel.exp() * same).sum(1)
    teacher = teacher_transition(kernel, same)
    torch.testing.assert_close(degree @ teacher, degree)
    _, _, _, stats = controls(torch.eye(12, dtype=torch.float64), y)
    assert stats["a7_tv_degree"] < 1e-12
    assert stats["a7_tv_uniform"] < 1e-12


@pytest.mark.parametrize("tied", [False, True])
def test_bootstrap_eer_matches_explicit_weighted_pairs(tied):
    y = np.repeat(np.arange(5), 4)
    z = np.random.default_rng(6).normal(size=(len(y), 10))
    if tied:
        z[1:10] = z[0]
    split = _split(y)
    neg, pos = _scores(z, split)
    i, j = np.nonzero(np.isfinite(neg))
    samples, truth = [], []
    for w in (np.ones(5, dtype=int), np.array([2, 0, 1, 0, 2]), np.array([0, 0, 0, 4, 1])):
        genuine = np.repeat(pos, w[y[split["genuine"][0]]])
        impostor = np.repeat(neg[i, j], w[y[i]] * w[y[j]])
        samples.append((w, len(genuine), len(impostor)))
        scores = -np.r_[genuine, impostor]
        order = np.argsort(scores)
        truth.append(_roc(scores[order], order < len(genuine))[0])
    np.testing.assert_allclose(eer_draws(z, split, samples, "cpu"), truth, atol=1e-12)


def test_time_matching_uses_common_support_and_completed_points():
    curves = {
        "A0": (np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 0.2, 0.3, 0.6])),
        "A3": (np.array([1.0, 2.5, 3.5, 3.9]), np.array([0.0, 0.3, 0.5, 0.8])),
    }
    ref, other = match(curves, 2, 4)
    assert ref["common_times"] == other["common_times"] == 2
    assert other["interpolated_tar"] == pytest.approx(0.3)
    assert other["last_completed_tar"] == pytest.approx(0.15)


def test_filename_matching_uses_same_person_and_exact_gap():
    numbers = np.array([14, 16, 18, 20, 1, 3, 30])
    labels = np.array([0, 0, 0, 0, 1, 1, 1])
    genuine = np.array([0, 1, 2, 4]), np.array([1, 2, 3, 5])
    row = group_rates(numbers, labels, genuine, np.array([True, False, False, True]))
    assert row["within_pairs"] == 3
    assert row["matched_identities"] == row["matched_groups"] == 1
    assert row["within_matched_pairs"] == 2
    assert row["within_matched_tar"] == 0.5
    assert row["across_matched_tar"] == 0
