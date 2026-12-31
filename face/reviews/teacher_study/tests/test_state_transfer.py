"""Small end-to-end transfer without any real benchmark features."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from face.reviews.teacher_study.analysis import state_transfer as tr
from face.reviews.teacher_study.analysis.cfp import unit
from face.reviews.teacher_study.analysis.state_model import features, verify


def test_endpoint_and_reference_slots_are_disjoint():
    z = np.arange(4 * 5).reshape(5, 4, 1)
    b = z[:, :2] + 100
    for (i, j), (x, r, d) in zip(
        combinations(range(4), 2), tr.rotations(z, b), strict=True
    ):
        assert x.shape == (2, 1, 5, 1)
        np.testing.assert_array_equal(x[:, 0], z[:, [i, j]].swapaxes(0, 1))
        np.testing.assert_array_equal(
            np.sort(np.column_stack([x[0, 0], x[1, 0], r[:, :, 0]])), z[:, :, 0]
        )
        assert d is b
    with pytest.raises(ValueError):
        list(tr.rotations(z[:, :3], b))


def test_matched_ties_and_absent_reference_fallback():
    z = np.diag([2.0, 2.0, 1.0])[None]
    assert tr.positive_cut(z, 1) == 2
    assert tr.positive_cut(z, 0) == np.inf
    x = np.array([[1.0, 0.0], [0.0, 1.0]])[:, None, None]
    refs = np.tile([-1.0, 0.0], (3, 1))
    np.testing.assert_allclose(features(x, refs, 0)["updated"], x)


@pytest.mark.parametrize(
    ("coverage", "shots", "slots"),
    [("half", 2, 12), ("half", 1, 12), ("full", 2, 6), ("external", 0, 6)],
)
def test_frozen_head_and_pooled_counts(coverage, shots, slots):
    rng = np.random.default_rng(731)
    n = 14
    z = unit(rng.normal(size=(n, 1, 14)) + 0.95 * rng.normal(size=(n, 4, 14)))
    donor = unit(rng.normal(size=(n, 2, 14)))
    model = json.loads(
        (Path(__file__).resolve().parents[1] / "results/state/heads.json").read_text()
    )["cnn"]
    arrays, covered = tr.matrices(z, donor, model, coverage, shots)
    assert arrays[tr.PRIMARY].shape == (slots, n, n)
    if coverage == "half":
        assert np.all(covered[:6] != covered[6:])
    for slot in (0, slots - 1):
        x, r, b = list(tr.rotations(z, donor))[slot % 6]
        bank = b.copy()
        bank[covered[slot], :shots] = r[covered[slot], :shots]
        a = x[0, 0, 3]
        c = x[1, 0, 8]
        for u, v in [(a, c), (c, a)]:
            single = verify(u, v, bank.reshape(-1, 14), model)
            assert single == pytest.approx(arrays[tr.PRIMARY][slot, 3, 8])
    rows = list(tr.metrics(arrays, covered, model))
    assert len(rows) == 6 * len(arrays)
    for row in rows:
        assert row["genuine"] == n * slots
        assert row["impostors"] == n * (n - 1) * slots
        assert row["fa"] == sum(row["fa" + str(i)] for i in range(3))
        assert row["tp"] == row["tp_in"] + row["tp_out"]
        if row["rule"] == "roc":
            assert row["fa"] <= row["impostors"] // row["denom"]
    for c, m in tr.intervals(arrays, covered, model, False):
        for rule in ("roc", "fixed", "equal_tar"):
            for method, letter in [(tr.PRIMARY, "a"), ("cross", "b")]:
                row = next(
                    r
                    for r in rows
                    if r["denom"] == c["denom"]
                    and r["rule"] == rule
                    and r["method"] == method
                )
                for key in ("fa", "tp", "fa1"):
                    expected = (
                        m[key + "_" + letter]
                        if rule == "equal_tar"
                        else c[f"{rule}_{key}_{letter}"]
                    )
                    assert row[key] == expected


def test_donor_inventory_cannot_drift(tmp_path):
    folder = tmp_path / "paired"
    folder.mkdir()
    for n in (779, 778):
        counts = np.repeat(np.arange(1, 5), [4067, n, 291, 610])
        np.savez(
            folder / "block-0000.npz", labels=np.repeat(np.arange(len(counts)), counts)
        )
        if n == 779:
            tr.check_inventory(tmp_path)
        else:
            with pytest.raises(ValueError, match="779"):
                tr.check_inventory(tmp_path)


def test_reverse_controls_and_repeat_match_original():
    from face.reviews.teacher_study.analysis import state_repeat, state_reverse

    rng = np.random.default_rng(927)
    n = 17
    z = unit(rng.normal(size=(n, 1, 16)) + 0.8 * rng.normal(size=(n, 4, 16)))
    donor = unit(rng.normal(size=(n, 2, 16)))
    model = json.loads(
        (Path(__file__).resolve().parents[1] / "results/state/heads.json").read_text()
    )["vit"]
    original, mask = tr.matrices(z, donor, model, "half", 2)
    variants, covered = state_reverse.panels(
        list(tr.rotations(z, donor)), model, "pooled"
    )
    np.testing.assert_array_equal(covered, mask)
    for name in state_reverse.KEEP:
        np.testing.assert_allclose(variants[name], original[name])
    assert (variants["separate"] <= variants["top_match"] + 1e-12).all()
    assert (variants["separate"] <= variants[tr.PRIMARY] + 1e-12).all()
    assert (variants["binary_bounded"] >= variants[tr.PRIMARY] - 1e-12).all()
    signal = tr.metrics(original, mask, model)
    reference = {
        r["method"]: r for r in signal if r["rule"] == "fixed" and r["denom"] == 1000
    }
    for row in state_repeat.trial(z, donor, model):
        assert row["outside"] == row["inside"] == 12 * n
        for k in ("tp", "fa", "tp_in", "tp_out", "fixed", "lost", "fa0", "fa1", "fa2"):
            assert row[k] == reference[row["method"]][k]
