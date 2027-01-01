"""Synthetic factorial checks for pairing, replay identity and input selection."""

import csv
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import image_factorial as ev
from face.studies import image_report


def _panels(tmp_path, monkeypatch, *, five=False, include_u=True):
    views = 5 if five else 10
    shape = (6, views, 8)
    monkeypatch.setattr(image_report, "FIVE_SHAPE" if five else "SHAPE", shape)
    rng = np.random.default_rng(102)
    on, original, late = (tmp_path / name for name in ("on", "original", "late"))
    for seed in ev.SEEDS:
        directory = f"seed-{seed}"
        for root in (on, original, late):
            (root / directory).mkdir(parents=True)
        arms = ("A0", "A3", "A5v2", "U") if include_u else ("A0", "A3", "A5v2")
        for root, names in (
            (on, arms),
            (original, ("A5v2", "U")),
            (late, ("A0", "A3")),
        ):
            for arm in names:
                z = rng.normal(size=(2, *shape)) + rng.normal(size=(2, shape[0], 1, 8))
                v, t = z / np.linalg.norm(z, axis=-1, keepdims=True)
                np.savez(root / directory / f"{arm}.npz", val=v, test=t)
        # Different ZIP encoding, identical arrays.
        with np.load(on / directory / "A0.npz") as replay:
            np.savez_compressed(
                original / directory / "A0.npz", test=replay["test"], val=replay["val"]
            )
    return on, original, late


def _read(out, table):
    with (out / f"{table}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_interaction_order_and_paired_intervals():
    levels = {
        "on_A0": 0.60,
        "on_A3": 0.62,
        "on_A5v2": 0.68,
        "on_U": 0.63,
        "late_A0": 0.66,
        "late_A3": 0.71,
        "original_A0": 0.60,
        "original_A5v2": 0.70,
        "original_U": 0.72,
    }
    scores = {key: np.full((4, 9, 101), x) for key, x in levels.items()}
    noise = np.linspace(-0.05, 0.05, 100)
    # Shared noise across histories, then opposite seed-specific noise.
    for arm in ("on_A5v2", "original_A5v2"):
        scores[arm][:, :, 1:] += noise
    scores["original_A5v2"][:, :, 1:] += np.array([1, -1, 1, -1])[:, None, None] * noise
    metrics, contrasts = ev.summaries(scores)
    assert len(metrics) == 45 and len(contrasts) == 14 * 5 * 9
    expected = {
        "on_graph": 0.08,
        "on_kl": 0.06,
        "on_mass": 0.02,
        "on_a5_vs_u": 0.05,
        "on_u_vs_off": 0.03,
        "after_a5_graph": 0.04,
        "after_a5_kl": -0.01,
        "after_a5_mass": 0.05,
        "interaction_graph": -0.04,
        "interaction_kl": -0.07,
        "interaction_mass": 0.03,
        "on_a5_vs_original_A5v2": -0.02,
        "on_a5_vs_original_A0": 0.08,
        "on_a5_vs_original_U": -0.04,
    }
    means = {
        r["contrast"]: r
        for r in contrasts
        if r["seed"] == "mean" and r["metric"] == "tar_1000"
    }
    assert means.keys() == expected.keys()
    for label, point in expected.items():
        assert_allclose(means[label]["delta"], point)
        if label.startswith("interaction"):
            assert_allclose(
                [means[label]["ci95_low"], means[label]["ci95_high"]], point
            )
    assert means["interaction_graph"]["negative_seeds"] == 4
    assert means["interaction_mass"]["positive_seeds"] == 4
    assert any(
        r["contrast"] == "interaction_graph" and r["seed"] == 42 and r["ci95_high"] > 0
        for r in contrasts
    )


@pytest.mark.parametrize("five", [False, True])
def test_standalone_then_combined_reuses_only_aggregate_draws(
    tmp_path, monkeypatch, five
):
    on, original, late = _panels(tmp_path, monkeypatch, five=five)
    cache, first, out = (tmp_path / name for name in ("cache", "first", "all"))
    calls = []
    original_score = image_report._score

    def track(path, reps, is_five):
        calls.append((path, reps, is_five))
        return original_score(path, reps, is_five)

    monkeypatch.setattr(image_report, "_score", track)
    args = [
        "image_factorial",
        "--on",
        str(on),
        "--out",
        str(first),
        "--cache",
        str(cache),
        "--reps",
        "9",
    ]
    if five:
        args.append("--five")
    monkeypatch.setattr(sys, "argv", args)
    ev.main()
    assert len(calls) == 16 and all(reps == 9 and f == five for _, reps, f in calls)
    rows = _read(first, "metrics")
    assert len(rows) == 20 and len(_read(first, "contrasts")) == 225
    assert {r["source"] for r in rows} == {"on"}
    assert {r["method"] for r in rows} == {"A0", "A3", "A5v2", "U"}
    assert {r["bootstrap_seed"] for r in rows} == {"7811"}
    for path in cache.iterdir():
        assert np.load(path, allow_pickle=False).shape == (9, 10)
    ev.run(on, out, original=original, late=late, cache=cache, reps=9, five=five)
    assert len(calls) == 32  # original A0 matched the replay and was reused
    combined = _read(out, "metrics")
    assert [r for r in combined if r["source"] == "on"] == rows
    assert len(combined) == 45 and len(_read(out, "contrasts")) == 630
    assert {p.name for p in out.iterdir()} == {"metrics.csv", "contrasts.csv"}
    replay = [r["tar_1000"] for r in rows if r["method"] == "A0"]
    base = [
        r["tar_1000"]
        for r in combined
        if r["method"] == "A0" and r["source"] == "original"
    ]
    assert replay == base
    with pytest.raises(FileExistsError):
        ev.run(on, out)


@pytest.mark.parametrize("split", ["val", "test"])
def test_replay_must_match_on_both_splits_before_scoring(tmp_path, monkeypatch, split):
    on, original, late = _panels(tmp_path, monkeypatch)
    path = on / "seed-45" / "A0.npz"
    with np.load(path) as f:
        arrays = dict(f)
    x = arrays[split]
    x[-1, -1, -1] = np.nextafter(x[-1, -1, -1], 1.0)
    np.savez(path, **arrays)
    monkeypatch.setattr(
        image_report, "_score", lambda *_: pytest.fail("scored before replay check")
    )
    out = tmp_path / "report"
    with pytest.raises(ValueError, match=f"45 on {split}"):
        ev.run(on, out, original=original, late=late)
    assert not out.exists()


def test_require_u_and_cache_depends_on_inputs(tmp_path, monkeypatch):
    on, original, late = _panels(tmp_path, monkeypatch, include_u=False)
    cache = tmp_path / "draws"
    with pytest.raises(FileNotFoundError):
        ev.score_on(on, cache=cache, reps=5)
    for seed in ev.SEEDS:
        folder = on / f"seed-{seed}"
        (folder / "U.npz").write_bytes((original / folder.name / "U.npz").read_bytes())
    data = ev.score_on(on, cache=cache, reps=5)
    metrics, contrasts = ev.summaries(data)
    assert len(metrics) == 20 and len(contrasts) == 225
    assert len(list(cache.iterdir())) == 16
    path = on / "seed-43" / "A3.npz"
    with np.load(path) as f:
        x, y = f["val"], f["test"]
    np.savez(path, val=-x, test=y)
    refreshed = ev.score_on(on, cache=cache, reps=5)
    assert len(list(cache.iterdir())) == 17
    assert_array_equal(data["on_A3"], refreshed["on_A3"])
    assert ev.score_on(on, cache=cache, reps=6)["on_A3"].shape == (4, 9, 7)
    assert len(list(cache.iterdir())) == 33
    with pytest.raises(ValueError, match="both"):
        ev.run(on, tmp_path / "wrong", original=original)
    with pytest.raises(ValueError, match="both"):
        ev.run(on, tmp_path / "wrong", late=late)
    (on / "seed-42" / "U.npz").unlink()
    with pytest.raises(FileNotFoundError):
        ev.score_on(on, reps=2)
    with pytest.raises(ValueError):
        ev.score_on(on, reps=0)


def _audit_rows():
    return [
        {
            "seed": seed,
            "matched_epoch2": True,
            "epoch31_fields": 26,
            "epoch31_max_abs_error": 0.0,
            "matched_history": True,
            "matched_epoch77": True,
        }
        for seed in reversed(ev.SEEDS)
    ]


def _write_audit(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_combined_cli_accepts_complete_audit(tmp_path, monkeypatch):
    on, original, late = _panels(tmp_path, monkeypatch)
    audit, out = tmp_path / "history_audit.csv", tmp_path / "combined"
    _write_audit(audit, _audit_rows())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "image_factorial",
            "--on",
            str(on),
            "--original",
            str(original),
            "--late",
            str(late),
            "--audit",
            str(audit),
            "--out",
            str(out),
            "--reps",
            "3",
        ],
    )
    ev.main()
    assert len(_read(out, "contrasts")) == 630


@pytest.mark.parametrize(
    "defect",
    [
        "missing_flag",
        "missing_file",
        "missing_seed",
        "extra_seed",
        "duplicate_seed",
        "missing_column",
        "matched_epoch2",
        "matched_history",
        "matched_epoch77",
        "nonzero",
        "underflow",
        "nan",
        "empty",
    ],
)
def test_combined_cli_rejects_failed_audit_before_scoring(
    tmp_path, monkeypatch, capsys, defect
):
    audit = tmp_path / "history_audit.csv"
    args = [
        "image_factorial",
        "--on",
        "on",
        "--original",
        "original",
        "--late",
        "late",
        "--out",
        str(tmp_path / "out"),
    ]
    rows = _audit_rows()
    if defect == "missing_seed":
        rows.pop()
    elif defect == "extra_seed":
        rows.append({**rows[0], "seed": 46})
    elif defect == "duplicate_seed":
        rows[-1]["seed"] = rows[0]["seed"]
    elif defect == "missing_column":
        for row in rows:
            del row["matched_history"]
    elif defect.startswith("matched_"):
        rows[-1][defect] = False
    elif defect in ("nonzero", "underflow", "nan", "empty"):
        rows[-1]["epoch31_max_abs_error"] = {
            "nonzero": "1e-12",
            "underflow": "1e-500",
            "nan": "NaN",
            "empty": "",
        }[defect]
    if defect != "missing_flag":
        args.extend(["--audit", str(audit)])
    if defect != "missing_file":
        _write_audit(audit, rows)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(
        ev, "run", lambda **_: pytest.fail("scoring ran before a valid audit")
    )
    with pytest.raises(SystemExit) as error:
        ev.main()
    assert error.value.code == 2
    assert "--audit" in capsys.readouterr().err
