"""Small end-to-end checks and identities used by the single-image report."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from face.reviews.teacher_study.analysis.cfp import unit
from face.reviews.teacher_study.analysis.compact_degree import blocks
from face.reviews.teacher_study.analysis.compact_teacher import (
    flatten,
    moments,
    solve,
    whitening,
)
from face.reviews.teacher_study.analysis.compact_train import (
    initializations,
    schedule,
    train,
)
from face.reviews.teacher_study.analysis.fit_compact import fit_head
from face.reviews.teacher_study.analysis.run_compact import comparisons, models

ROOT = Path(__file__).resolve().parents[1] / "results" / "compact"


def groups():
    rng = np.random.default_rng(81)
    return [unit(rng.normal(size=(13, shots, 12))) for shots in (2, 3, 4)]


def test_degree_is_fixed_input_intervention():
    z = np.random.default_rng(38).normal(size=(13, 14, 9))
    fixed = z[:, [0, 10, 1, 11, 2, 12, 3, 13]]
    for shots in (2, 4, 8):
        np.testing.assert_array_equal(blocks(z, shots).reshape(13, 8, -1), fixed)
    with pytest.raises(ValueError):
        blocks(z, 3)


def test_whitening_makes_uniform_returns_invisible():
    fit = moments(groups())
    w = whitening(fit.total, 1)

    def metric(key):
        u = solve(fit.graphs[key], w, 5)
        return u @ u.T

    np.testing.assert_allclose(metric("uniform"), metric("half_self"), atol=1e-12)


def test_training_only_cli_matches_evaluation_projection():
    g = groups()
    heads = {name: head for name, head, _ in models(g, {}, moments(g), 5)}
    x = flatten(g)
    for graph, label in (("two_move", "plain"), ("mix_move", "rank")):
        head = fit_head(g, 5, graph, label == "rank")
        np.testing.assert_allclose(head.encode(x), heads[f"{graph}_{label}"].encode(x))
    names = list(comparisons(heads))
    assert len(set(names)) == len(names)
    assert all(k in heads for left, right in names for k in (*left, *right))


def test_schedule_and_paired_warmup():
    g = groups()
    ids, batches = schedule(g, 42, epochs=3)
    for batch in batches:
        assert torch.equal(torch.cat(batch).sort().values, torch.arange(len(ids)))
        assert len(set(ids[batch[0]].tolist())) == 32
        assert not set(ids[batch[1]].tolist()).intersection(ids[batch[0]].tolist())
    start = dict(initializations(g, 5))["two_move"]
    x = torch.tensor(flatten(g), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        a, h = train(x, ids, batches, start, "A0", 42)
        b, j = train(x, ids, batches, start, "A5v2", 42)
    assert h[:2] == j[:2]
    assert j[2]["auxiliary"] > 0 and h[2]["auxiliary"] == 0
    assert np.linalg.norm(a.matrix - b.matrix) > 0


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_published_scores_and_all_paired_contrasts():
    ref = {}
    for r in records("scores"):
        key = r["encoder"], int(r["k"]), r["split"], r["method"]
        assert key not in ref
        ref[key] = r
        assert (int(r["genuine"]), int(r["impostors"])) == (6320, 992240)
        for d in (1000, 10000):
            assert int(r[f"fa_{d}"]) <= 992240 // d
            assert float(r[f"tar_{d}"]) == int(r[f"tp_{d}"]) / 6320
        assert float(r["tar_10000"]) <= float(r["log_tar"]) <= float(r["tar_1000"])
    assert len(ref) == 408
    seen = set()
    for c in records("contrasts"):
        tag = (c["encoder"], int(c["k"]), "check")
        key = (*tag, c["lhs"], c["rhs"])
        assert key not in seen
        seen.add(key)
        for metric in ("log_tar", "tar_1000", "tar_10000"):
            a, b = [
                sum(float(ref[(*tag, name)][metric]) for name in c[k].split("+"))
                for k in ("lhs", "rhs")
            ]
            assert float(c[metric + "_delta"]) == pytest.approx(a - b)
            assert float(c[metric + "_low"]) <= float(c[metric + "_high"])
    assert len(seen) == 264


def test_finetune_is_paired_and_seed_averaged():
    rows = records("finetune")
    assert len(rows) == 48
    assert len(records("epochs")) == 6 * len(rows)
    for r in records("finetune_contrasts"):
        values = []
        for side in ("lhs", "rhs"):
            keep = [
                row
                for row in rows
                if row["encoder"] == r["encoder"]
                and row["initial"] + "_" + row["loss"] == r[side]
            ]
            assert sorted(row["seed"] for row in keep) == ["42", "43", "44"]
            values.append(np.mean([float(row["log_tar"]) for row in keep]))
        assert float(r["log_tar_delta"]) == pytest.approx(values[0] - values[1])
