"""Synthetic factorial rows and ordered late-on verification exports."""

import csv
import sys

import numpy as np
import pytest

from face.studies import image_counts, image_factorial, image_on_counts, image_report


def _study(root, monkeypatch, *, five=False):
    for module in (image_counts, image_report):
        monkeypatch.setattr(module, "SHAPE", (16, 10, 12))
        monkeypatch.setattr(module, "FIVE_SHAPE", (32, 5, 12))
    shape = image_counts.FIVE_SHAPE if five else image_counts.SHAPE
    rng = np.random.default_rng(711)

    def panel():
        x = rng.standard_normal(shape, dtype=np.float32)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    for arm in ("A0", "A3", "A5v2", "U"):
        for seed in (42, 43, 44, 45):
            folder = root / f"seed-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            val, test = panel(), panel()
            np.savez(folder / f"{arm}.npz", val=val, test=test)
    scores = image_factorial.score_on(root, reps=2, five=five)
    return image_factorial.summaries(scores)[0]


def _write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("five", [False, True])
def test_cli_replays_all_seeds_and_filters_other_sources(tmp_path, monkeypatch, five):
    on, metrics, out = (
        tmp_path / "on",
        tmp_path / "metrics.csv",
        tmp_path / "counts.csv",
    )
    rows = _study(on, monkeypatch, five=five)
    if five:
        # The pooled report can contain other policies with identical arm names.
        rows.extend([{**r, "source": "late", "tar_1000": -1} for r in rows])
    _write(metrics, rows)
    args = [
        "image_on_counts",
        "--on",
        str(on),
        "--metrics",
        str(metrics),
        "--out",
        str(out),
    ]
    if five:
        args.append("--five")
    monkeypatch.setattr(sys, "argv", args)
    image_on_counts.main()
    with out.open() as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 32
    assert {(r["method"], r["seed"], r["denom"]) for r in results} == {
        (arm, str(seed), d)
        for arm in ("A0", "A3", "A5v2", "U")
        for seed in (42, 43, 44, 45)
        for d in ("1000", "10000")
    }
    for row in results:
        assert row["source"] == "on"
        assert int(row["genuine"]) == (320 if five else 720)
        assert int(row["impostors"]) == (12400 if five else 12000)
        assert float(row["tar"]) == int(row["tp"]) / int(row["genuine"])
        assert float(row["fmr"]) == int(row["fa"]) / int(row["impostors"])
    with pytest.raises(FileExistsError):
        image_on_counts.main()


@pytest.mark.parametrize(
    "defect", ["arm", "partial", "duplicate", "source", "mean", "seed"]
)
def test_reject_incomplete_or_inconsistent_metrics_before_output(
    tmp_path, monkeypatch, defect
):
    on, metrics, out = (
        tmp_path / "on",
        tmp_path / "metrics.csv",
        tmp_path / "counts.csv",
    )
    rows = _study(on, monkeypatch)
    if defect == "arm":
        rows = [r for r in rows if r["method"] != "U"]
    elif defect == "partial":
        del rows[-2]
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "source":
        rows[-1]["source"] = "original"
    elif defect == "mean":
        rows[-1]["log_tar"] += 1e-6
    else:
        rows[-2]["far_10000"] += 1 / 49_950_000
    _write(metrics, rows)
    with pytest.raises(ValueError):
        image_on_counts.run(on, metrics, out)
    assert not out.exists()


def test_all_nine_point_estimates_are_checked(tmp_path, monkeypatch):
    rows = _study(tmp_path, monkeypatch, five=True)
    metrics, out = tmp_path / "metrics.csv", tmp_path / "counts.csv"
    keys = image_report.METRICS
    assert len(keys) == 9
    for key in keys:
        changed = {**rows[0], key: rows[0][key] + 1e-8}
        _write(metrics, [changed, *rows[1:]])
        with pytest.raises(ValueError, match=key):
            image_on_counts.run(tmp_path, metrics, out, five=True)
        assert not out.exists()
