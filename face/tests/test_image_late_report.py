"""Paired synthetic late switches. The original A0 must never enter this study."""

import csv
import sys
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import image_late_report as late
from face.studies import image_report


def _results():
    return {
        (seed, arm): {name: np.full(1001, 0.72) for name in image_report.METRICS}
        for seed, arm in product((42, 43, 44, 45), ("A5v2", "A3", "A0"))
    }


def test_three_contrasts_pair_before_taking_percentiles():
    data = _results()
    noise = np.linspace(-0.05, 0.05, 1000)
    for i, seed in enumerate(image_report.SEEDS):
        for arm, gain in (("A5v2", 0.005), ("A3", 0.004), ("A0", 0)):
            draws = data[seed, arm]["tar_1000"]
            draws[0] += gain
            draws[1:] += gain + noise
        data[seed, "A5v2"]["tar_1000"][1:] += (-1) ** i * noise
    metrics, contrasts, decisions = late.summaries(data)
    assert (len(metrics), len(contrasts), len(decisions)) == (15, 135, 6)
    means = {
        (r["method"], r["control"]): r
        for r in contrasts
        if r["seed"] == "mean" and r["metric"] == "tar_1000"
    }
    actual = {("A5v2", "A3"): 0.001, ("A3", "A0"): 0.004, ("A5v2", "A0"): 0.005}
    assert set(means) == set(actual)
    for pair, change in actual.items():
        assert_allclose(
            [means[pair][k] for k in ("delta", "ci95_low", "ci95_high")], change
        )
    primary = [row for row in decisions if row["primary"]]
    assert len(primary) == 1 and primary[0]["equivalence"] == "inside"
    assert primary[0]["status"] == "inside"
    assert primary[0]["method"] == "A5v2" and primary[0]["control"] == "A3"
    assert all(r["equivalence"] is None for r in decisions if r["denom"] == 10000)


@pytest.mark.parametrize("sign", [-1, 1])
def test_both_equivalence_checks_are_strict_and_distinct(sign):
    data = _results()
    for seed in image_report.SEEDS:
        data[seed, "A5v2"]["tar_1000"][1:] += sign * 0.003
    row = late.summaries(data)[2][0]
    assert not row["cal_ci_inside"] and row["roc_point_inside"]
    assert row["equivalence"] == "not_shown" and row["status"] == "unresolved"
    for seed in image_report.SEEDS:
        data[seed, "A5v2"]["tar_1000"][1:] = 0.72
        data[seed, "A5v2"]["roc_1000"][0] += sign * 0.003
    row = late.summaries(data)[2][0]
    assert row["cal_ci_inside"] and not row["roc_point_inside"]
    assert row["equivalence"] == "not_shown" and row["status"] == "unresolved"


@pytest.mark.parametrize("sign", [-1, 1])
def test_meaningful_direction_requires_ci_seed_consistency_and_roc(sign):
    data = _results()
    for i, seed in enumerate(image_report.SEEDS):
        for d in (1000, 10000):
            curves = data[seed, "A5v2"]
            curves[f"tar_{d}"][0] += sign * (0.004 if i < 3 else 0)
            curves[f"tar_{d}"][1:] += sign * 0.0035
            curves[f"roc_{d}"][0] += sign * 0.0001
    gate = "meaningful_gain" if sign == 1 else "meaningful_loss"
    for row in late.summaries(data)[2][:2]:
        assert row[gate]
        assert row["status"] == ("gain" if sign > 0 else "loss")
        assert row["meaningful_gain"] != row["meaningful_loss"]
    data[44, "A5v2"]["tar_1000"][0] = 0.72
    data[42, "A5v2"]["tar_1000"][0] += sign * 0.004
    for seed in image_report.SEEDS:
        data[seed, "A5v2"]["roc_10000"][0] = 0.72
    assert not any(r[gate] for r in late.summaries(data)[2][:2])
    for seed in image_report.SEEDS:
        data[seed, "A5v2"]["roc_10000"][0] += sign * 0.001
        data[seed, "A5v2"]["tar_10000"][1:] = 0.72
    assert not late.summaries(data)[2][1][gate]


def test_cli_reads_only_original_a5v2_and_new_a3_a0(tmp_path, monkeypatch):
    original, switches, out = (tmp_path / p for p in ("original", "late", "report"))
    x = np.eye(3)[:, None].repeat(10, axis=1)
    monkeypatch.setattr(image_report, "SHAPE", x.shape)
    for seed in image_report.SEEDS:
        directory = f"seed-{seed}"
        for folder in (original, switches):
            (folder / directory).mkdir(parents=True)
        np.savez(original / directory / "A5v2.npz", val=x, test=x)
        np.savez(switches / directory / "A3.npz", val=x, test=x)
        np.savez(switches / directory / "A0.npz", val=x, test=x)
        (original / directory / "A0.npz").write_bytes(b"must not read")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "image_late_report",
            "--embeddings",
            str(original),
            "--late",
            str(switches),
            "--out",
            str(out),
        ],
    )
    late.main()
    for name, size in (("metrics", 15), ("contrasts", 135), ("decisions", 6)):
        with (out / f"{name}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == size
        if name == "metrics":
            assert all(
                r["reps"] == "1000" and r["bootstrap_seed"] == "7811" for r in rows
            )
            assert {r["source"] for r in rows if r["method"] == "A0"} == {"late"}
    with pytest.raises(FileExistsError):
        late.run(original, switches, out)


def test_invalid_draws_or_missing_exports_are_rejected(tmp_path):
    data = _results()
    data[42, "A0"]["tar_1000"] = np.zeros(1000)
    with pytest.raises(ValueError):
        late.summaries(data)
    del data[42, "A0"]
    with pytest.raises(ValueError):
        late.summaries(data)
    out = tmp_path / "new"
    with pytest.raises(FileNotFoundError):
        late.run(tmp_path / "old", tmp_path / "switches", out)
    with pytest.raises(ValueError):
        late.run(tmp_path, tmp_path, out)
    assert not out.exists()
