"""Frozen subject complement, sign tests and calibration transfer."""

import csv
import random

import numpy as np
import pytest

from face.studies import support_replication as replica


def test_only_remaining_subjects_in_the_archive():
    old = list(range(2000, 4000))
    random.Random(2027).shuffle(old)
    ids = set(map(str, [*range(2000), *old[:1000], *range(4000, 8000)]))
    assert replica.subjects(ids) == sorted(old[1000:])
    ids.remove(str(old[0]))
    ids.add(str(old[-1]))
    with pytest.raises(ValueError, match="Inventory"):
        replica.subjects(ids)


def test_exact_directional_tests_and_holm_order_with_ties():
    records = []
    for i in range(1, 11):
        records.extend(
            [
                {"panel": i, "method": "h3", "absent_excess_loss": 0.5},
                {
                    "panel": i,
                    "method": "h3_flat",
                    "absent_excess_loss": 0.5 if i == 1 else (-0.1 if i == 2 else 0.1),
                },
            ]
        )
    raw, reduction, left = replica.decisions(records)
    assert raw["positive"] == 10 and raw["holm"] == 3 / 1024
    assert reduction["ties"] == 1 and reduction["positive"] == 9
    assert reduction["p"] == 1 / 512 and reduction["holm"] == 2 / 512
    assert left["p"] == left["holm"] == 11 / 1024
    with pytest.raises(ValueError, match="panel"):
        replica.decisions(records[:-1])


def test_transfer_uses_fixed_cutoffs_and_all_ordered_pairs(monkeypatch, tmp_path):
    # Return a constant to exercise equality on the covered threshold and
    # strict rejection if a different frozen calibration threshold is used.
    monkeypatch.setattr(replica, "METHODS", ("fixed",))

    def fixed(query, reference):
        assert query.shape == (960, 512) and reference.shape == (640, 512)
        return {"fixed": np.broadcast_to(0.5, (960, 960))}, {}

    monkeypatch.setattr(replica, "scores", fixed)
    file = tmp_path / "frozen.csv"
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pool", "method", "threshold"])
        for pool in replica.POOLS:
            writer.writerow([pool, "fixed", 0.5 if pool == "covered" else 0.51])
    rows = replica.verify(np.broadcast_to(0, (200, 20, 512)), np.arange(200).reshape(2, 100), file)
    assert len(rows) == 5
    for r in rows:
        assert r["positive"] == 2 * 960 * 11 and r["negative"] == 2 * 960 * 948
        assert r["tar"] == r["far"] == float(r["calibration"] == "covered")
