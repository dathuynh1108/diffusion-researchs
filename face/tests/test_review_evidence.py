"""Recheck the public review evidence without images, embeddings or a GPU."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from face.studies import routing_replication as routing
from face.studies import support_replication as swaps
from face.studies import transfer_short as short
from face.studies import transfer_trial as trial

REVIEWS = Path(__file__).resolve().parents[1] / "reviews"


def rows(name):
    with (REVIEWS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def digest(name):
    return hashlib.sha256((REVIEWS / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_prior_cutoffs_and_replication_checksums():
    assert digest("intervention/paths/rates.csv") == routing.CUTOFF_HASH
    replay = json.loads((REVIEWS / "replication/provenance.json").read_text())
    for seed in ("42", "44"):
        assert digest(f"replication/seed{seed}.csv") == replay["seeds"][seed]["summary_sha256"]
    previous = {
        (r["gallery"], r["method"]): r for r in rows("../reports/digiface/connectivity/rates.csv")
    }
    seen = 0
    for row in rows("intervention/paths/rates.csv"):
        method = "weighted_centroid" if row["method"] == "centroid" else row["method"]
        if (row["pool"], method) in previous:
            old = previous[row["pool"], method]
            assert abs(float(row["threshold"]) - float(old["threshold"])) < 1e-12
            for k in ("genuine_pairs", "impostor_pairs", "true_accepts", "false_accepts"):
                assert row[k] == old[k]
            seen += 1
    assert seen == 6


def test_directed_swaps_recover_the_sign_tests():
    data = rows("intervention/disjoint/support.csv")
    for r in data:
        r["panel"] = int(r["panel"])
        for key in ("absent", "genuine"):
            delta = sum(
                sign * int(r[f"{key}_{label}"])
                for sign, label in [
                    (1, "real_lost"),
                    (-1, "real_fixed"),
                    (-1, "sham_lost"),
                    (1, "sham_fixed"),
                ]
            ) / int(r["triples"])
            assert delta == pytest.approx(float(r[key + "_excess_loss"]))
        r["absent_excess_loss"] = float(r["absent_excess_loss"])
    for expected, observed in zip(
        swaps.decisions(data), rows("intervention/disjoint/primary.csv"), strict=True
    ):
        for k, value in expected.items():
            if k == "contrast":
                assert value == observed[k]
            else:
                assert value == pytest.approx(float(observed[k]))


def test_unchanged_start_states_and_normalized_updates():
    updates = rows("transfer/updates.csv")
    runs = rows("transfer/short/updates.csv")
    assert len(updates) == len(trial.METHODS) * trial.EPISODES * len(trial.SNAPSHOTS)
    assert len(runs) == len(short.ARMS) * short.STEPS
    for field in ("base_loss", "base_norm"):
        x = np.array([float(r[field]) for r in updates]).reshape(-1, len(trial.METHODS))
        assert np.ptp(x, axis=1).max() == 0
    for row in updates + runs:
        assert np.isfinite([float(v) for k, v in row.items() if k != "method"]).all()
        ratio = float(row["scale"]) * float(row["aux_norm"]) / float(row["base_norm"])
        expected = 0 if row["method"] in ("A0", "repeat_A0") else 0.1
        assert ratio == pytest.approx(expected, abs=1e-6)
    rates = {r["method"]: r for r in rows("transfer/short/rates.csv")}
    assert dict(rates["A0"], method="repeat_A0") == rates["repeat_A0"]
    for r in rates.values():
        assert float(r["tar"]) == int(r["true_accepts"]) / int(r["genuine_pairs"])
        assert float(r["far"]) == int(r["false_accepts"]) / int(r["impostor_pairs"])


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_new_panels_keep_the_roc_budget_and_reproduce_all_primary_tests(backend):
    data = rows(f"routing/{backend}/panels.csv")
    assert len(data) == 10 * len(routing.POOLS) * len(routing.METHODS)
    for row in data:
        for field in set(row) - {"pool", "method"}:
            row[field] = int(row[field])
    direct = {(r["panel"], r["pool"]): r for r in data if r["method"] == "cosine"}
    for r in data:
        a = direct[r["panel"], r["pool"]]
        assert r["matched_false_accepts"] <= a["accepted_impostor"]
        for key in ("genuine", "impostor"):
            assert (
                r["accepted_" + key] - a["accepted_" + key] == r["extra_" + key] - r["lost_" + key]
            )
    for actual, name in ((routing.aggregate(data), "rates"), (routing.decisions(data), "primary")):
        for expected, published in zip(actual, rows(f"routing/{backend}/{name}.csv"), strict=True):
            for key, value in expected.items():
                if isinstance(value, str):
                    assert value == published[key]
                else:
                    assert value == pytest.approx(float(published[key]))
