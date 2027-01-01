"""Independent pair inventory and point-replay checks using synthetic vectors."""

import csv
import sys

import numpy as np
import pytest

from face.studies import image_counts as audit
from face.studies import image_late_report, image_report, image_verify


def _unit(rng, five=False):
    x = rng.standard_normal(audit.FIVE_SHAPE if five else audit.SHAPE, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_block_pairs_match_explicit_unordered_enumeration(monkeypatch):
    monkeypatch.setattr(audit, "SHAPE", (7, 10, 8))
    monkeypatch.setattr(audit, "BLOCK", 3)
    z = _unit(np.random.default_rng(81))
    genuine, impostors = audit._pairs(z)
    flat = z.reshape(70, 8).astype(float)
    flat /= np.linalg.norm(flat, axis=-1, keepdims=True)
    i, j = np.triu_indices(70, 1)
    values = np.sum(flat[i] * flat[j], axis=-1)
    same = i // 10 == j // 10
    np.testing.assert_allclose(np.sort(genuine), np.sort(values[same]), atol=1e-14)
    np.testing.assert_allclose(np.sort(impostors), np.sort(values[~same]), atol=1e-14)
    with pytest.raises(ValueError, match="FP32"):
        audit._pairs(z.astype(float))
    z[0, 0] = 0
    with pytest.raises(ValueError, match="unit"):
        audit._pairs(z)


def test_transfer_can_exceed_budget_and_boundary_ties_are_rejected(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audit, "SHAPE", (20, 10, 20))
    val = np.repeat(np.eye(20, dtype=np.float32)[:, None], 10, axis=1)
    test = np.repeat(val[:1], 20, axis=0)
    path = tmp_path / "tied.npz"
    np.savez(path, val=val, test=test)
    rows = audit._score(path)
    assert [r["budget"] for r in rows] == [19, 1]
    for row in rows:
        assert row["threshold"] == row["val_fa"] == 0
        assert row["roc_threshold"] == 1
        assert row["tp"] == row["val_tp"] == row["genuine"] == 900
        assert row["fa"] == row["impostors"] == 19000
        assert row["tar"] == row["fmr"] == 1
        assert row["roc_tp"] == row["roc_fa"] == row["log_tar"] == 0


def _five_points(val, test):
    """Enumerate the full upper triangle and sort all negative scores."""

    def scores(z):
        x = z.astype(float).reshape(-1, z.shape[-1])
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        i, j = np.triu_indices(len(x), 1)
        same = i // 5 == j // 5
        values = (x @ x.T)[i, j]
        return values[same], np.sort(values[~same])[::-1]

    _, calibration = scores(val)
    genuine, negatives = scores(test)
    tail = (negatives[:, None] >= genuine).mean(axis=0)
    points = {"log_tar": -np.log10(np.clip(1000 * tail, 0.1, 1)).mean()}
    for d in (1000, 10000):
        cut = calibration[len(calibration) // d]
        points[f"threshold_{d}"] = cut
        points[f"tar_{d}"] = (genuine > cut).mean()
        points[f"far_{d}"] = (negatives > cut).mean()
        points[f"roc_{d}"] = (genuine > negatives[len(negatives) // d]).mean()
    # Supply the one dummy draw required by the report schema.
    return {key: np.repeat(value, 2) for key, value in points.items()}


def _study(tmp_path, monkeypatch, switched, five=False):
    monkeypatch.setattr(audit, "SHAPE", (18, 10, 12))
    monkeypatch.setattr(audit, "FIVE_SHAPE", (36, 5, 12))
    monkeypatch.setattr(audit, "BLOCK", 7)
    monkeypatch.setattr(image_report, "DRAWS", 1)
    report = image_late_report if switched else image_report
    original, late = tmp_path / "original", tmp_path / "late"
    rng = np.random.default_rng(72)
    results = {}
    for seed in image_report.SEEDS:
        for arm in report.ARMS:
            parent = late if switched and arm != "A5v2" else original
            directory = parent / f"seed-{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            val, test = _unit(rng, five), _unit(rng, five)
            np.savez(directory / f"{arm}.npz", val=val, test=test)
            results[seed, arm] = (
                _five_points(val, test)
                if five
                else image_verify.summarize(val, test, reps=1)
            )
        if switched:
            (original / f"seed-{seed}" / "A0.npz").write_bytes(b"must not read")
            (late / f"seed-{seed}" / "A5v2.npz").write_bytes(b"must not read")
    metrics = report.summaries(results)[0]
    return original, late, metrics


def _write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("switched", [False, True])
@pytest.mark.parametrize("five", [False, True])
def test_cli_reproduces_both_reports(tmp_path, monkeypatch, switched, five):
    original, late, metrics = _study(tmp_path, monkeypatch, switched, five)
    source, out = tmp_path / "metrics.csv", tmp_path / "audit.csv"
    metrics[0]["threshold_1000"] += 1e-15
    _write(source, metrics)
    args = [
        "image_counts",
        "--embeddings",
        str(original),
        "--metrics",
        str(source),
        "--out",
        str(out),
    ]
    if switched:
        args.extend(["--late", str(late)])
    if five:
        args.append("--five")
    monkeypatch.setattr(sys, "argv", args)
    audit.main()
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (24 if switched else 40)
    for row in rows:
        assert int(row["genuine"]) == (360 if five else 810)
        assert int(row["impostors"]) == (15750 if five else 15300)
        assert row["source"] == (
            "late" if switched and row["method"] != "A5v2" else "original"
        )
        assert int(row["roc_fa"]) <= int(row["budget"])
        assert int(row["val_fa"]) <= int(row["budget"])
        assert float(row["tar"]) == int(row["tp"]) / int(row["genuine"])
        assert float(row["fmr"]) == int(row["fa"]) / int(row["impostors"])
    with pytest.raises(FileExistsError):
        audit.main()
    with pytest.raises(ValueError, match="FP32"):
        audit.run(
            original,
            source,
            tmp_path / "wrong.csv",
            late if switched else None,
            five=not five,
        )


@pytest.mark.parametrize("defect", ["duplicate", "missing", "mean", "seed", "source"])
def test_mismatch_never_writes_a_partial_audit(tmp_path, monkeypatch, defect):
    original, late, metrics = _study(tmp_path, monkeypatch, True)
    source, out = tmp_path / "metrics.csv", tmp_path / "audit.csv"
    if defect == "duplicate":
        metrics.append(metrics[-1])
    elif defect == "missing":
        metrics.pop()
    elif defect == "mean":
        metrics[-1]["roc_10000"] += 0.01
    elif defect == "seed":
        metrics[-2]["far_1000"] += 1 / 49_950_000
    else:
        metrics[0]["source"] = "late"
    _write(source, metrics)
    with pytest.raises(ValueError):
        audit.run(original, source, out, late=late)
    assert not out.exists()
