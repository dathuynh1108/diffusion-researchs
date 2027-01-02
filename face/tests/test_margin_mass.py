"""Initial gradient shares, conditional rivals and training-only I/O."""

import csv

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from face.studies import margin_geometry as geometry
from face.studies import margin_mass as study
from face.studies.quality_alignment import _unit


def _fixture(seed=587):
    rng = np.random.default_rng(seed)
    centers = _unit(rng.normal(size=(13, 18)))
    photos = _unit(centers[:, None] + 0.24 * rng.normal(size=(13, 5, 18)))
    return centers, torch.from_numpy(photos).float()


def test_mass_and_rival_probabilities_match_autograd():
    centers, photos = _fixture()
    y = torch.arange(len(centers)).repeat_interleave(5)
    c = F.linear(
        F.normalize(photos.flatten(0, 1)),
        F.normalize(torch.from_numpy(centers).float()),
    )
    c.requires_grad_()
    tables = study._tables(centers)
    for name in ("direct", "degree"):
        torch.testing.assert_close(tables["reverse_" + name], 1 - tables[name])
    for table in tables.values():
        ce, mass, q = study._distribution(c.detach(), y, table)
        assert torch.all(q.gather(1, y[:, None]) == 0)
        torch.testing.assert_close(q.sum(1), torch.ones_like(mass))
        loss = geometry.loss(c, y, table)
        torch.testing.assert_close(ce.mean(), loss)
        (grad,) = torch.autograd.grad(loss, c)
        grad.scatter_(1, y[:, None], 0)
        torch.testing.assert_close(
            grad * len(y) / geometry.SCALE, mass[:, None] * q, atol=3e-6, rtol=2e-5
        )


def test_conditional_distribution_and_chunked_gradient_summary():
    centers, photos = _fixture()
    small = {r["method"]: r for r in study.measure(centers, photos, chunk=6)}
    dense = {
        r["method"]: r for r in study.measure(centers, photos, chunk=len(centers) * 5)
    }
    for method, point in small.items():
        for key, value in point.items():
            if key != "method":
                assert value == pytest.approx(dense[method][key], abs=3e-6)
    assert (
        small["low"]["negative_mass"]
        < small["fixed"]["negative_mass"]
        < small["high"]["negative_mass"]
    )
    for method, angle in (("low", 0.4), ("fixed", 0.5), ("high", 0.6)):
        assert small[method]["conditional_tv"] < 1e-5
        assert small[method]["conditional_margin"] == pytest.approx(angle)
        assert small[method]["top1_change"] == 0
    for a, b in (
        ("direct", "reverse_direct"),
        ("two", "reverse"),
        ("degree", "reverse_degree"),
    ):
        assert small[a]["margin_under_fixed"] + small[b][
            "margin_under_fixed"
        ] == pytest.approx(1)


def test_degree_gradient_is_pooled_across_photos_before_dividing():
    centers, photos = _fixture()
    n = len(centers)
    labels = torch.arange(n).repeat_interleave(5)
    cos = F.linear(
        F.normalize(photos.flatten(0, 1)),
        F.normalize(torch.from_numpy(centers).float()),
    )
    _, _, degree = geometry.geometry(centers)
    raw_rank = geometry.ranked(np.broadcast_to(degree, (n, n)))
    percentile = (raw_rank + 1) / 2
    table = study._tables(centers)["reverse"]
    p = geometry.relative_logits(cos, labels, table).double().softmax(1)
    p.scatter_(1, labels[:, None], 0.0)
    p = p.numpy()
    r = next(r for r in study.measure(centers, photos) if r["method"] == "reverse")
    np.testing.assert_allclose(
        r["grad_log_degree"], (p * np.log(degree)).sum() / p.sum(), rtol=1e-6
    )
    np.testing.assert_allclose(
        r["grad_degree_rank"], (p * percentile[labels]).sum() / p.sum(), rtol=1e-6
    )
    np.testing.assert_allclose(
        r["grad_top_degree_decile"],
        (p * (percentile[labels] >= 0.9)).sum() / p.sum(),
        rtol=1e-6,
    )


def test_only_aggregate_training_records_written(tmp_path, monkeypatch):
    monkeypatch.setattr(study.image_train, "SEEDS", (42, 43))
    monkeypatch.setattr(
        study.margin_digi, "_inputs", lambda runs, seed: (None, *_fixture(seed))
    )
    monkeypatch.setattr(
        study.margin_digi,
        "_validation",
        lambda *_: pytest.fail("Unexpected validation"),
    )
    out = tmp_path / "mass"
    study.run(tmp_path, out)
    assert [f.name for f in out.iterdir()] == ["mass.csv"]
    with (out / "mass.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["seed"] == "mean":
            points = [
                q for q in rows if q["method"] == r["method"] and q["seed"] != "mean"
            ]
            assert len(points) == 2
            for key in r.keys() - {"seed", "method"}:
                assert float(r[key]) == pytest.approx(
                    np.mean([float(q[key]) for q in points])
                )
    with pytest.raises(FileExistsError):
        study.run(tmp_path, out)
