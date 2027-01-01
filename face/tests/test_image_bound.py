"""Synthetic checks of the per-anchor inequalities and paired sampling."""

import csv
import sys
from itertools import product

import numpy as np
import pytest
import torch

from face.studies import image_bound as study


def test_uniform_walk_has_reentry_but_zero_stay_divergence():
    values = study.bounds(np.eye(128).reshape(16, 8, 128))
    for t, row in values.items():
        p = 7 / 127
        m = 1 / 16 + (15 / 16) * (-1 / 127) ** t
        np.testing.assert_allclose(row["p"], p)
        np.testing.assert_allclose(row["q"], p**t)
        np.testing.assert_allclose(row["m"], m)
        np.testing.assert_allclose(row["reentry"], m - p**t, atol=1e-14)
        np.testing.assert_allclose(row["stay_kl"], 0, atol=1e-14)
        np.testing.assert_allclose(row["path_kl"], np.log(m / p**t), atol=1e-14)
    assert values[1]["conditional_kl"].max() < 1e-14
    assert values[2]["conditional_kl"].min() > 0


def test_endpoint_and_path_bounds_match_explicit_walks():
    x = np.random.default_rng(88).normal(size=(6, 12))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    weights = np.exp(8 * (x @ x.T - 1))
    np.fill_diagonal(weights, 0)
    student = weights / weights.sum(1, keepdims=True)
    p = student[:3, :3].sum(1)
    teacher = student[:3, :3] / p[:, None]
    for t, metrics in study.bounds(x.reshape(2, 3, -1)).items():
        # Enumerate all student paths from image 0 ending in the same owner.
        inside, stayed, target = np.zeros((3, 3))
        expected = 0.0
        for path in product(range(6), repeat=t):
            if path[-1] >= 3:
                continue
            prev = (0, *path[:-1])
            prob = student[prev, path].prod()
            inside[path[-1]] += prob
            if max(path) < 3:
                weight = teacher[prev, path].prod()
                stayed[path[-1]] += prob
                target[path[-1]] += weight
                expected += weight * np.log(p[list(prev)]).sum()
        q, m = stayed.sum(), inside.sum()
        keep = target > 0
        u = target[keep]
        v = (inside[keep] / m) / u
        half = u @ (v - 1) ** 2 / 2
        check = {
            "m": m,
            "q": q,
            "exit": 1 - q,
            "leak": 1 - m,
            "reentry_share": (m - q) / m,
            "conditional_kl": -u @ np.log(v),
            "stay_kl": u @ np.log(u * q / stayed[keep]),
            "v_half": half,
            "endpoint_lower": half / v.max() ** 2,
            "endpoint_upper": half / v.min() ** 2,
            "expected_log_w": expected,
            "path_kl": np.log(m) - expected,
            "path_upper": np.log(m / q) + ((t - 1) * np.ptp(np.log(p))) ** 2 / 8,
        }
        check["mixture_upper"] = check["stay_kl"] + np.log(m / q)
        for key, value in check.items():
            assert metrics[key].dtype == torch.float64
            assert metrics[key][0, 0].item() == pytest.approx(value, abs=1e-12)


def test_concentration_uses_all_anchors_before_taking_quantiles():
    assert study._concentration([np.zeros(128)])["kl_top1_share"] is None
    rows = [np.zeros(100), np.ones(99), np.array([101.0])]
    result = study._concentration(rows)
    assert result["kl_top1_share"] == pytest.approx(102 / 200)
    assert result["kl_median"] == 0.5
    assert result["kl_p90"] == result["kl_p99"] == 1


def test_pk_draws():
    draws = list(study._draws(study.TRAIN_SHAPE, np.random.default_rng(7812)))
    assert len(draws) == 100
    for owners, views in draws:
        assert owners.shape == (16, 1) and len(np.unique(owners)) == 16
        assert views.shape == (16, 8)
        assert all(len(np.unique(row)) == 8 for row in views)


def test_cli_uses_only_val_and_repeats_draws_across_arms_and_seeds(
    tmp_path, monkeypatch
):
    shape = (18, 10, 24)
    monkeypatch.setattr(study, "TRAIN_SHAPE", shape)
    monkeypatch.setattr(study, "SHAPE", shape)
    monkeypatch.setattr(study, "BATCHES", 2)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    z = np.random.default_rng(77).normal(size=shape).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    fit, fit_a5, root, out = (tmp_path / s for s in ("fit", "a5", "val", "out.csv"))
    fit.mkdir()
    fit_a5.mkdir()
    for seed in study.SEEDS:
        folder = root / f"seed-{seed}"
        folder.mkdir(parents=True)
        for arm, source in (("A0", fit), ("A5v2", fit_a5)):
            np.save(source / f"seed-{seed}.npy", z)
            # Accessing the object-valued test array would fail allow_pickle=False.
            np.savez(folder / f"{arm}.npz", val=z, test=np.array([None]))
    args = ["image_bound", "--fit", str(fit), "--fit-a5", str(fit_a5)]
    args.extend(["--embeddings", str(root), "--out", str(out)])
    monkeypatch.setattr(sys, "argv", args)
    study.main()
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 64
    assert {r["rows"] for r in rows} == {"256"}
    assert {r["arm"] for r in rows} == {"A0", "A5v2"}
    for split, t in product(("train", "val"), range(1, 5)):
        group = [r for r in rows if (r["split"], int(r["depth"])) == (split, t)]
        assert len(group) == 8
        assert len({r["conditional_kl"] for r in group}) == 1
    with pytest.raises(FileExistsError):
        study.main()


def test_nonunit_and_wrong_shape_fail_before_drawing():
    for z in (np.zeros((16, 8, 3)), np.ones((16, 7, 3))):
        with pytest.raises(ValueError, match="finite unit"):
            list(study._summaries(z, (16, 8, 3), np.random.default_rng(7812)))
