"""CPU-only checks of planned exposure. No data or training required."""

import json
import sys

import pytest
import torch

from face import dynamic_study as study
from face.experiments import coefficient
from face.long_study import config


def test_lr_control_matches_epoch_end_scheduler(tmp_path):
    base = config(tmp_path)
    arms = study.variants(base, 42, match_lr=True)
    control = arms["A5v2-lr-matched"]
    early = arms["A5v2-early"]
    graph = control["graph"]
    assert graph == {**arms["A5v2"]["graph"], "beta": graph["beta"]}
    assert graph["beta"] == pytest.approx(0.02202166832127)

    train = base["train"]
    n = train["batches_per_epoch"]
    optimizer = torch.optim.SGD([torch.zeros(())], lr=train["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train["epochs"])
    expected = 0.0
    for e in range(train["epochs"]):
        lr = optimizer.param_groups[0]["lr"]
        expected += lr * sum(coefficient(early["graph"], e, b, n) for b in range(n))
        optimizer.step()  # No gradients. Advance the scheduler as in train.py.
        schedule.step()
    assert study.exposure(control, lr_weighted=True) == pytest.approx(expected, rel=1e-12)
    assert study.exposure(control) > study.exposure(early)


@pytest.mark.parametrize("enabled", [False, True])
def test_lr_control_cli_plan(monkeypatch, capsys, enabled):
    flags = ["--match-lr"] if enabled else []
    monkeypatch.setattr(sys, "argv", ["dynamic_study", "--seeds", "42", *flags])
    study.main()
    rows = {r["arm"]: r for r in json.loads(capsys.readouterr().out)}
    assert len(rows) == (7 if enabled else 6)
    assert ("A5v2-lr-matched" in rows) == enabled
    assert all(("lr_beta_sum" in row) == enabled for row in rows.values())
    if enabled:
        assert rows["A0"]["lr_beta_sum"] == 0
        target = rows["A5v2-early"]["lr_beta_sum"]
        assert rows["A5v2-lr-matched"]["lr_beta_sum"] == pytest.approx(target)
        assert target / rows["A5v2-weak"]["lr_beta_sum"] == pytest.approx(1.916891)
