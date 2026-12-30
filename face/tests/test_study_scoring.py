"""CPU-only checks of the frozen study. All inputs are generated in this file."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from face import long_study, metrics
from face.studies import paired_test as paired
from face.studies import prepare_eval, score


def test_primary_far_preserves_ties_and_separates_test_ranking():
    # 11,100 impostor pairs support only the first of the three study FARs.
    labels = torch.arange(75).repeat_interleave(2)
    separated = torch.eye(75).repeat_interleave(2, dim=0)
    tied = torch.zeros_like(separated)
    tied[:, 0] = 1
    data = {
        ("A0", 42): {"val": separated, "test": tied},
        ("A3", 42): {"val": tied, "test": tied},
    }
    ranking = {}
    result = paired.paired_test(
        data, {"val": labels, "test": labels + 100}, draws=8, ranking=ranking
    )
    first, *other = result["comparisons"]["A3_vs_A0"]
    assert paired.FARS == (1e-3, 1e-4, 1e-5)
    assert result["test"]["impostor_pairs"] == 11100
    assert first["delta_tar"] == first["delta_far"] == -1
    assert all(not point["supported"] for point in other)
    # At the test-derived boundary all scores tie and the group is rejected.
    assert ranking["A0", 42][0]["false_accepts"] == 0
    assert ranking["A0", 42][0]["true_accepts"] == 0


def test_paired_bootstrap_matches_exhaustive_calibration(monkeypatch):
    # Larger FARs allow small fixtures to exercise every operating point.
    targets = (0.15, 0.05, 0.01)
    monkeypatch.setattr(paired, "FARS", targets)
    monkeypatch.setattr(score, "FARS", targets)
    seeds = (42, 43, 44)
    labels = {
        "val": torch.arange(18).repeat_interleave(3),
        "test": torch.arange(18, 36).repeat_interleave(3),
    }
    rng = np.random.default_rng(3)
    data, ranking, reports, weighted = {}, {}, [], {}
    for method in (*paired.METHODS, "S0", "S3", "S6", "S7"):
        for seed in seeds:
            z = {s: torch.from_numpy(rng.normal(size=(len(y), 8))) for s, y in labels.items()}
            data[method, seed] = z
            val, test = [(z[s], labels[s]) for s in ("val", "test")]
            report = metrics.verify(val, test, fars=targets, balanced=True)
            reports.append(dict(experiment=method, seed=seed, **report))
            if method not in {"A3", "A0", "S3", "S0"}:
                continue
            # Independently enumerate every pair for the schedule interaction.
            v, t = [metrics._score(split, 5000)[0] for split in (val, test)]
            draws = np.random.default_rng(101)
            weighted[method, seed] = []
            for _ in range(32):
                thresholds, _ = metrics._rates(v, targets, rng=draws)
                _, rates = metrics._rates(t, targets, thresholds, rng=draws)
                weighted[method, seed].append([[p["tar"], p["far"]] for p in rates])

    result = paired.paired_test(data, labels, draws=32, ranking=ranking)
    assert len(result["comparisons"]) == 9
    assert set(result["schedule_interactions"]) == {"A3", "A6", "A7"}
    assert result["valid_draws"] == 32
    score.cross_check(reports, result, seeds)
    avg = {m: np.mean([weighted[m, s] for s in seeds], axis=0) for m in ("A3", "A0", "S3", "S0")}
    did = (avg["A3"] - avg["S3"]) - (avg["A0"] - avg["S0"])
    for i, pt in enumerate(result["schedule_interactions"]["A3"]):
        for j, rate in enumerate(("tar", "far")):
            expected = np.quantile(did[:, i, j], [0.025, 0.975])
            assert pt[f"delta_{rate}_ci95"] == pytest.approx(expected)
    roc = metrics.verify((data["A3", 42]["test"], labels["test"]), fars=targets)
    for point, expected in zip(ranking["A3", 42], roc["operating_points"], strict=True):
        assert point == dict(target_far=expected["target_far"], **expected["val"])


@pytest.mark.parametrize("method,epoch,wrapped", [("A3", 30, False), ("A5v2", 77, True)])
def test_panel_reads_moved_runs_and_fails_on_prefix_change(tmp_path, method, epoch, wrapped):
    root = tmp_path / "study"
    results = root / "results" if wrapped else root
    warmup = results / "warmup" / "seed-42"
    trial = results / method / "seed-42"
    for path in (warmup, trial):
        path.mkdir(parents=True)
    config = long_study.config(tmp_path / "old-machine")
    config["train"]["epochs"] = epoch
    metadata = {
        "world_size": 1,
        "amp_enabled": True,
        "fingerprints": score.TRAINING,
        "graph_scope": "per-rank",
        "eligible_ids": 1400,
        "samples": {"train": 44800, "val": 3000},
    }
    for folder, name, length in ((warmup, "A0", 2), (trial, method, epoch)):
        run = dict(metadata, config=long_study.trial(config, name, 42))
        for i in range(1, length + 1):
            log = {"epoch": i, "train": {"loss": 2.0}}
            (folder / f"epoch-{i:04d}.json").write_text(json.dumps(log))
        state = dict(run, format="face-v1", epoch=length, encoder={"fixture": torch.ones(1)})
        torch.save(state, folder / "last.pt")
        if folder == warmup:
            marker = {
                "epochs": 2,
                "sha256": hashlib.sha256((folder / "last.pt").read_bytes()).hexdigest(),
            }
            (folder / "ready.json").write_text(json.dumps(marker))
        else:
            run["shared_arcface_prefix"] = marker
        (folder / "run.json").write_text(json.dumps(run))
    args = (root, [method], [42], epoch)
    (row,) = score.panel(*args, short=epoch == 30)
    assert row[:4] == ("S3" if epoch == 30 else method, 42, epoch, trial / "last.pt")
    (trial / "epoch-0001.json").write_text("{}")
    with pytest.raises(ValueError, match="Different warmup log"):
        score.panel(*args, short=epoch == 30)


def test_cli_preflights_both_schedules_before_opening_fresh_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argv = [
        "score",
        "--root",
        "runs/face-long",
        "--data",
        "data/fresh",
        "--device",
        "cpu",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    calls = []

    def record(root, methods, seeds, epochs, *, short=False):
        calls.append((root, tuple(methods), seeds, epochs, short))
        return []

    monkeypatch.setattr(score, "panel", record)
    with pytest.raises(FileNotFoundError) as error:
        score.main()
    assert Path(error.value.filename) == Path("data/fresh/manifest.json")
    assert calls == [
        (
            Path("runs/face-long"),
            ("A0", "A3", "A5v2", "A6", "A7"),
            (42, 43, 44),
            77,
            False,
        ),
        (Path("runs/face-full"), ("A0", "A3", "A6", "A7"), (42, 43, 44), 30, True),
    ]


def test_fresh_data_rejects_wrong_archive_or_cohort_before_loading_images(tmp_path):
    archive = tmp_path / "archives" / prepare_eval.ARCHIVE
    archive.parent.mkdir()
    archive.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="size mismatch"):
        prepare_eval.prepare(tmp_path, tmp_path / "pilot", tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()
    manifest = {
        "seed": 2027,
        "sha256": prepare_eval.SHA256,
        "identity_overlap": 0,
        "decoded_rgb_overlap": 0,
        "pilot_identities_checked": 2000,
        "pilot_images_checked": 50800,
        "splits": {"val": {"fingerprint": "changed"}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fingerprints"):
        score.fresh_splits(tmp_path)
