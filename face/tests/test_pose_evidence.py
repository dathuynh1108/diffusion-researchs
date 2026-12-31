"""Audit the published pose diagnostics without private arrays or models."""

import csv
from pathlib import Path

import numpy as np
import pytest

from face.studies.pose_ties import nearest, shortlist

BASE = Path(__file__).resolve().parents[1] / "reviews" / "manifold"


def rows(name):
    with (BASE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_nearest_uses_ground_truth_while_top_two_is_label_free():
    scores = np.array([[0.2, 0.201, 0.8], [0.6, 0.1, 0.602], [0.0, 0.501, 0.5]])
    a, n = nearest(scores)
    assert a.tolist() == [0, 2] and n.tolist() == [1, 1]
    a, p, q = shortlist(scores)
    assert a.tolist() == [1, 2] and p.tolist() == [2, 1] and q.tolist() == [0, 2]
    assert len(shortlist(np.array([[0.005, 0], [0, 0.005]]))[0]) == 0


def test_cross_protocol_and_held_pair_totals():
    data = rows("study/pairs.csv")
    detail = rows("study/pairs_folds.csv")
    assert len(data) == 22 and len(detail) == 220
    for r in data:
        sub = [x for x in detail if x["model"] == r["model"] and x["protocol"] == r["protocol"]]
        assert sorted(int(x["fold"]) for x in sub) == list(range(1, 11))
        assert int(r["unique_pairs"]) == (6864 if r["protocol"] == "cfp_ff" else 7000)
        for prefix in ("", "far01_", "transfer_"):
            tp, fp = (int(r[prefix + k]) for k in ("true_accepts", "false_accepts"))
            assert float(r[prefix + "accuracy"]) == pytest.approx((tp + 3500 - fp) / 7000)
            assert float(r[prefix + "far"]) == pytest.approx(fp / 3500)


def test_bridge_replay_matches_full_graph():
    all_scores = rows("bridge/summary.csv")
    assert len(all_scores) == 20
    for model, folder in (("MBF", "fei_graph"), ("A0_frozen", "fei_graph_local")):
        raw = rows(folder + "/summary.csv")
        for r in all_scores:
            if r["model"] != model:
                continue
            if r["roster"].endswith("_side"):
                if r["method"] == "sym_a0":
                    assert 0 <= int(r["outer_first_wins"]) <= 400
                    assert 0 < int(r["both_paths"]) <= 400
                continue
            (ref,) = [
                x
                for x in raw
                if x["method"] == r["method"] and x["gallery"] == r["roster"] == x["calibration"]
            ]
            assert ref["impostors"] == r["impostor"]
            for key in ("true_accepts", "false_accepts", "genuine"):
                assert ref[key] == r[key]


def test_ties_and_template_changes_reconcile():
    for r in rows("contrast/ties.csv"):
        assert int(r["probes"]) == 447 * 20 * 2
        assert int(r["eligible"]) >= int(r["changed"]) >= int(r["gains"]) + int(r["losses"])
        assert float(r["gated_rank1"]) == pytest.approx(
            (int(r["direct"]) + int(r["gains"]) - int(r["losses"])) / int(r["probes"])
        )
        assert float(r["accuracy"]) == pytest.approx(
            (int(r["wins"]) + int(r["ties"]) / 2) / int(r["triples"])
        )
    for file in ("study/graph.csv", "study/templates.csv"):
        items = rows(file)
        index = {(r["model"], r["probe"], r["method"], r["roster"]): r for r in items}
        for (model, probe, method, _), r in index.items():
            base = index[model, probe, method, "FFFF"]
            assert int(r["true_accepts"]) == int(base["true_accepts"]) + int(r["gains"]) - int(
                r["losses"]
            )
