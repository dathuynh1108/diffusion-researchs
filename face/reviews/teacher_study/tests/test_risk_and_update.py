import csv
from math import comb
from pathlib import Path

import numpy as np
import torch
from face.reviews.teacher_study.analysis.adapter import build, fork, optimizer, step
from face.reviews.teacher_study.analysis.direction import train_step
from face.reviews.teacher_study.analysis.moments import certificate, max_rules, moment


def test_pac_and_mean():
    assert moment(140, 1) == 1 / comb(142, 2)
    assert moment(102, 1, 102) == 1 / 103**2
    assert certificate(461) > 1e-4 >= certificate(462)
    assert certificate(290, n=290) > 1e-4 >= certificate(291, n=291)
    assert (0.99**298) > 0.05 >= (0.99**299)


def test_complete_graph_strict_augmented():
    rng = np.random.default_rng(7210)
    raw = rng.normal(size=(15, 8))
    c = raw[:6]
    x, y = raw[6:10], raw[10:]
    _, decision = max_rules(c, x, y)
    for i, j in np.ndindex(decision.shape):
        z = np.vstack([c, x[i], y[j]])
        assert decision[i, j] == (
            np.sum(np.triu((z @ z.T) >= (z @ z.T)[-1, -2], 1)) == 1
        )
    assert not max_rules(c, c, c)[1].any()


def test_fork_copies_momentum_and_sign():
    m = build(77, "cpu")
    o = optimizer(m)
    data = torch.randn(100, 14, 512)
    data = torch.nn.functional.normalize(data + torch.randn(100, 1, 512), dim=-1)
    ids = torch.arange(16)
    step(m, o, data, ids, "A0")
    values = []
    for arm in ("A3", "A3", "profile", "KL", "reverse"):
        child, opt = fork(m, o)
        assert child["map"].weight.data_ptr() != m["map"].weight.data_ptr()
        u = opt.state[child["map"].weight]["momentum_buffer"]
        v = o.state[m["map"].weight]["momentum_buffer"]
        assert u.data_ptr() != v.data_ptr()
        torch.testing.assert_close(u, v)
        s = train_step(child, opt, data, ids, arm)
        assert torch.isfinite(s).all()
        values.append(child["map"].weight.detach())
    torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
    assert all(torch.linalg.norm(w - values[0]) > 0 for w in values[2:])
    assert ((values[-1] - values[0]) * (values[-2] - values[0])).sum() < 0


def test_published_mps_branches_are_matched():
    root = Path(__file__).resolve().parents[1] / "results"

    def table(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    log = table("mps/train.csv")
    assert len(log) == 576
    lookup = {(r["encoder"], r["seed"], r["arm"], int(r["epoch"])): r for r in log}
    for (model, seed, arm, ep), r in lookup.items():
        if ep <= 2 or (arm == "switch" and ep <= 6):
            for measure in ["arc", "extra", "graph", "total", "preclip"]:
                assert r[measure] == lookup[model, seed, "A5v2", ep][measure]
    s = table("mps/scores.csv")
    d = table("direction/scores.csv")
    unique = {
        (r["encoder"], r["seed"], r["rule"]): r
        for r in s
        if r["arm"] == "A3" and r["role"] == "profile"
    }
    assert len(d) == 252
    for r in d:
        if r["side"] != "both":
            continue
        ref = unique[r["encoder"], r["seed"], r["rule"]]
        assert int(r["tp"]) - int(ref["tp"]) == int(r["fixed"]) - int(r["lost"])
        assert int(r["fa"]) - int(ref["fa"]) == int(r["fa_new"]) - int(r["fa_gone"])


def test_certified_ranks():
    from face.reviews.teacher_study.analysis.certify import (
        accepted_rectangle,
        accepted_symmetric,
        certified_k,
        design,
    )

    for row in design():
        assert row["k_certified"] <= row["k_marginal"]
        assert row["upper95"] <= row["alpha"]
    assert certified_k(102, n=102) == 0
    assert certified_k(291, n=291) == 1
    assert certified_k(462) == 1
    n = 291
    c = np.zeros((n, n))
    t = np.array([[1.0, 0.0]])
    assert accepted_rectangle(c, np.zeros((1, n)), np.zeros((n, 2)), t).tolist() == [
        [True, False]
    ]
    a = np.zeros(462)
    assert accepted_symmetric(np.zeros(comb(462, 2)), a, a, 1)
    assert not accepted_symmetric(np.ones(comb(462, 2)), a, a, 1)
