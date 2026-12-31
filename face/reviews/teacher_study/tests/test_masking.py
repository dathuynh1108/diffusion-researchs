"""Synthetic checks of the matched exposure experiment in MASK_PLAN.md."""

import numpy as np
from face.reviews.teacher_study.analysis import masking
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from numpy.testing import assert_allclose, assert_array_equal


def _synthetic(n):
    rng = np.random.default_rng(1207)
    return unit(rng.normal(size=(n, 1, 12)) + rng.normal(size=(n, 14, 12)))


def test_matched_marginals_different_joint_exposure():
    cases = masking.settings(79)
    assert list(cases) == ["full", "half", "complement", "external"]
    assert [int(m.sum()) for m in cases.values()] == [79, 39, 40, 0]
    assert_array_equal(cases["half"], np.arange(79) < 39)
    off = ~np.eye(79, dtype=bool)
    for a, b, one in [("full", "external", 0), ("half", "complement", 4 * 39 * 40)]:
        assert_array_equal(cases[a], ~cases[b])
        assert (
            sum(int((m[:, None] ^ m[None, :])[off].sum()) for m in (cases[a], cases[b]))
            == one
        )


def test_fit_uses_exact_feature_prefixes_controls_and_diagonal_labels(monkeypatch):
    rng = np.random.default_rng(34)
    data = {k: rng.normal(size=(4, 4, 7, 7, 8)) for k in masking.settings(7)}
    calls = []

    def capture(x, same, tilt):
        assert tilt == 0
        calls.append((x, same))
        return 0.2, np.arange(1, len(x[0]) + 1, dtype=float)

    monkeypatch.setattr(masking, "_fit_logit", capture)
    trained = masking.train(data)
    widths = {"support": 3, "local": 6, "h2": 7, "h3": 8}
    controls = {
        "full": ["full"],
        "endpoints": ["full", "external"],
        "halves": ["half", "complement"],
    }
    assert len(calls) == len(trained) == 12
    for index, (key, (bias, coef)) in enumerate(trained.items()):
        scheme, kind = key.split("_")
        d = widths[kind]
        x, same = calls[index]
        expected = np.vstack(
            [data[k][..., :d].reshape(-1, d) for k in controls[scheme]]
        )
        assert_array_equal(x, expected)
        assert_array_equal(
            same, np.tile(np.eye(7, dtype=bool).ravel(), 16 * len(controls[scheme]))
        )
        assert len(coef) == d and bias == 0.2

    field = data["half"]
    gate = np.zeros(field.shape[:-1], dtype=bool)
    scores, returned = masking.predict((field, {}, gate), trained)
    assert_array_equal(returned, gate)
    for name, (bias, coef) in trained.items():
        assert_allclose(
            scores[name], bias + np.einsum("...k,k->...", field[..., : len(coef)], coef)
        )


def test_features_ignore_mask_label_at_fixed_bank_and_gate_cut():
    z, donors = np.split(_synthetic(18), 2)
    mask = masking.settings(len(z))["half"]
    x, mu, _, second = masking.prepare(z, donors, mask)
    limit = np.median(second)
    fields, plain, gate = masking.features(z, donors, mask, limit)
    assert fields.shape == (4, 4, 9, 9, 8)
    assert set(plain) == {"cosine", "centroid", "only_f", "cross"}
    expected = (second[:4, None, :, None] > limit) & (second[None, 4:, None, :] > limit)
    assert_array_equal(gate, expected)
    assert gate.any() and not gate.all()
    assert_allclose(
        fields[..., 1], np.broadcast_to(second[:4, None, :, None], gate.shape)
    )
    assert_allclose(
        fields[..., 2], np.broadcast_to(second[None, 4:, None, :], gate.shape)
    )
    for j, a, b in [(0, x, x), (3, mu, x), (4, x, mu), (5, mu, mu)]:
        assert_allclose(
            fields[..., j], np.einsum("pid,fjd->pfij", a[:4], b[4:]), atol=1e-14
        )
    graphs, _ = masking.roster(z, donors, mask)
    for j, name in [(6, "h2"), (7, "h3")]:
        assert_allclose(fields[..., j], np.log1p(graphs[name]))
    direct, _ = masking.measures((x, mu, x, second), limit)
    assert_allclose(plain["cross"], (direct["only_p"] + direct["only_f"]) / 2)
    # Swap the six reference shots and invert membership: identical bank and endpoints.
    swapped, other = z.copy(), donors.copy()
    swapped[:, 4:10] = donors[:, 4:10]
    other[:, 4:10] = z[:, 4:10]
    other[:, :4] = other[:, 10:] = np.nan
    same, controls, routed = masking.features(swapped, other, ~mask, limit)
    assert_array_equal(same, fields)
    assert_array_equal(routed, gate)
    for name in plain:
        assert_array_equal(controls[name], plain[name])
    # The external calibration limit may route controls, never the fitted fields.
    unaltered, off, closed = masking.features(z, donors, mask, 1.1)
    assert_array_equal(unaltered, fields)
    assert not closed.any()
    assert_array_equal(off["only_f"], plain["cosine"])


def test_order_and_test_scores_do_not_change_transferred_cuts():
    raw = np.array([[8, 9, 7], [4, 6, 8], [6, 3, 5]])[None, None]
    scores = {"cosine": raw, "centroid": 12 - raw, "halves_local": 2 * raw - 5}
    gate = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1]], dtype=bool)[None, None]
    mask = np.array([True, True, False])
    shifts = {"half": 2, "external": 1, "complement": -2, "full": -1}
    cal = {
        k: ({name: s + v for name, s in scores.items()}, gate)
        for k, v in shifts.items()
    }
    rows = list(masking.assess(cal, (scores, gate), mask, 3))
    assert rows == list(
        masking.assess(dict(reversed(cal.items())), (scores, gate), mask, 3)
    )
    other = list(masking.assess(cal, (scores, gate), ~mask, 3))
    off = ~np.eye(3, dtype=bool)
    assert len(rows) == 9
    for row, inverted in zip(rows, other, strict=True):
        kind, rule = row["method"], row["rule"]

        def threshold(v, rule=rule):
            return (
                np.sort(v[..., off].ravel())[-3]
                + {"worst_cal": 2, "transfer": -1, "roc": 0}[rule]
            )

        base = raw > threshold(raw)
        s = scores[kind]
        t = threshold(s)
        if kind == "centroid":
            if rule == "roc":
                budget = int((base & gate & off).sum())
                assert budget == 1
                t = np.sort(s[gate & off])[-budget - 1]
            accept = np.where(gate, s > t, base)
        else:
            accept = s > t
        assert row["threshold"] == t
        assert row["tp"] == accept[..., ~off].sum()
        assert row["fa"] == accept[..., off].sum()
        assert row["fa"] == sum(row[f"fa_cov{i}"] for i in range(3))
        for i in range(3):
            assert row[f"fa_cov{i}"] == inverted[f"fa_cov{2 - i}"]
    changed = {k: v + 100 for k, v in scores.items()}
    shifted = list(masking.assess(cal, (changed, gate), mask, 3))
    for a, b in zip(rows, shifted, strict=True):
        assert b["threshold"] == a["threshold"] + (100 if a["rule"] == "roc" else 0)


def test_full_size_trial_keeps_roles_separate_and_gate_calibration_external(
    monkeypatch,
):
    z = _synthetic(474)
    blocks = np.split(z, 6)
    masks = masking.settings(79)
    support = masking.prepare(blocks[2], blocks[3], masks["external"])[-1].ravel()
    gate_cut = np.sort(support)[-7]  # 632 calibration endpoints, six allowed through.
    original = masking.features
    fit_model = masking.train
    training = {}
    calls = []

    def traced(main, donors, mask, limit):
        block = next(i for i, b in enumerate(blocks) if np.shares_memory(main, b))
        assert block in (0, 2, 4)
        assert_array_equal(main, blocks[block])
        assert_array_equal(donors, blocks[block + 1])
        assert limit == (0.0 if block == 0 else gate_cut)
        calls.append((block, mask.copy()))
        result = original(main, donors, mask, limit)
        if block == 0:
            label = next(
                k for k, active in masks.items() if np.array_equal(mask, active)
            )
            training[label] = result[0]
        return result

    def fit_only(fields):
        assert fields.keys() == training.keys() == masks.keys()
        for k in fields:
            assert_array_equal(fields[k], training[k])
        return fit_model(fields)

    monkeypatch.setattr(masking, "train", fit_only)
    monkeypatch.setattr(masking, "features", traced)
    rows = list(masking.run_one(z))
    for index in (0, 2, 4):
        assert_array_equal([m for i, m in calls if i == index], list(masks.values()))
    assert len(rows) == 4 * 2 * 3 * 16
    assert len(
        {(r["coverage"], r["denom"], r["rule"], r["method"]) for r in rows}
    ) == len(rows)
    for r in rows:
        assert r["genuine"] == 1264 and r["impostors"] == 98592
        assert sum(r[f"fa_cov{i}"] for i in range(3)) == r["fa"]
        if r["rule"] == "roc":
            assert r["fa"] <= 98592 // r["denom"]
        if r["coverage"] == "full":
            assert r["fa_cov2"] == r["fa"]
        if r["coverage"] == "external":
            assert r["fa_cov0"] == r["fa"]


def test_same_ten_permutations_for_both_encoders(monkeypatch):
    data = Panel(np.arange(474)[:, None, None], np.zeros((474, 1)))
    rng = np.random.default_rng(18071)
    calls = []

    def record(z):
        calls.append(z.ravel())
        yield {}

    monkeypatch.setattr(masking, "run_one", record)
    rows = list(masking.run({"a": data, "b": data}))
    assert len(calls) == len(rows) == 20
    for trial in range(10):
        expected = rng.permutation(474)
        for j, name in enumerate(("a", "b")):
            i = 2 * trial + j
            assert rows[i] == {"trial": trial, "encoder": name}
            assert_array_equal(calls[i], expected)
