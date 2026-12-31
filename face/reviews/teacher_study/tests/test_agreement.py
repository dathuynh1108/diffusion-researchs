"""Synthetic agreement checks and comparison of the published aggregate controls."""

import csv
from pathlib import Path

import numpy as np
from face.reviews.teacher_study.analysis import agreement
from face.reviews.teacher_study.analysis.cfp import unit
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit


def _synthetic(n):
    rng = np.random.default_rng(3031)
    return unit(rng.normal(size=(n, 1, 16)) + rng.normal(size=(n, 14, 16)))


def test_log_agreement_probability_identity_and_extreme_logits():
    a = np.array([-9.0, -1.2, 0, 2.8])[:, None]
    b = np.array([-1.5, 0, 2.2, 6.1])
    p, q = expit(a), expit(b)
    score = agreement.log_agreement(a, b)
    assert_allclose(score, np.log(2 * (p * q + (1 - p) * (1 - q))), atol=1e-12)
    assert_allclose(score, agreement.log_agreement(-b, -a))
    assert_allclose(score[:, 1], 0, atol=1e-15)
    assert_allclose(agreement.log_agreement(1000, -1000), np.log(4) - 1000)
    assert_allclose(agreement.log_agreement(-1000, -1000), np.log(2))


def test_reference_order_statistics_interactions_and_mask_swap():
    z, donors = np.split(_synthetic(18), 2)
    mask = agreement.settings(9)["half"]
    obs = agreement.observe(z, donors, mask, 0.4)
    refs = np.vstack([(z if keep else donors)[i, 4:10] for i, keep in enumerate(mask)])
    endpoints = np.concatenate([z[:, 10:], z[:, :4]], axis=1).swapaxes(0, 1)
    ordered = np.sort(endpoints @ refs.T, axis=-1)
    second = ordered[..., -2]
    assert_allclose(obs["second"], second)
    assert_allclose(obs["gap"], second - ordered[..., -7])
    p, f = np.broadcast_arrays(second[:4, None, :, None], second[None, 4:, None, :])
    direct = np.einsum("pid,fjd->pfij", endpoints[:4], endpoints[4:])
    assert_allclose(
        agreement.interaction(obs),
        np.stack([direct, p, f, abs(p - f), p * f], -1),
        atol=1e-14,
    )
    # Keep every image used for scoring fixed, while reversing nominal membership.
    other, aux = z.copy(), donors.copy()
    other[:, 4:10], aux[:, 4:10] = donors[:, 4:10], z[:, 4:10]
    altered = agreement.observe(other, aux, ~mask, 0.4)
    for k in obs:
        assert_array_equal(altered[k], obs[k])


def test_training_targets_shuffle_people_once_and_keep_complementary_labels(
    monkeypatch,
):
    n = 79
    masks = agreement.settings(n)
    rng = np.random.default_rng(322)
    obs = {
        k: {
            "gap": rng.random((8, n)),
            "second": rng.random((8, n)),
            "cosine": rng.random((4, 4, n, n)),
            "cross": rng.random((4, 4, n, n)),
        }
        for k in ("half", "complement")
    }
    calls = []

    def record(x, y, tilt):
        assert tilt == 0
        calls.append((x, y))
        return len(calls) - 1, np.zeros(x.shape[1])

    monkeypatch.setattr(agreement, "_fit_logit", record)
    model = agreement.fit(obs, masks)
    assert len(calls) == len(model) == 9
    for k in ("nonlinear", "cosine", "cross"):
        x, labels = calls[model[k][0]]
        assert x.shape == (32 * n * n, 5 if k == "nonlinear" else 1)
        assert_array_equal(labels, np.tile(np.eye(n, dtype=bool).ravel(), 32))
    permutation = np.random.default_rng(24887).permutation(n)
    target = np.stack([masks["half"], masks["complement"]])
    assert not np.array_equal(target, target[:, permutation])
    for kind in ("second", "gap", "shuffled"):
        key = "second" if kind == "shuffled" else kind
        expected = target[:, permutation] if kind == "shuffled" else target
        for role, start in (("p", 0), ("f", 4)):
            x, y = calls[model[kind, role][0]]
            assert_array_equal(
                x[:, 0],
                np.stack([o[key][start : start + 4] for o in obs.values()]).ravel(),
            )
            assert_array_equal(
                y.reshape(2, 4, n), np.repeat(expected[:, None], 4, axis=1)
            )


def test_each_teacher_adds_one_log_factor_to_both_controls():
    z, aux = np.split(_synthetic(30), 2)
    masks = agreement.settings(15)
    obs = {k: agreement.observe(z, aux, masks[k], 0.4) for k in ("half", "complement")}
    model = agreement.fit(obs, masks)
    target = agreement.observe(z, aux, masks["external"], 0.4)
    scores = agreement.predict(target, model)
    assert len(scores) == 9 and "oracle" not in scores
    for name in ("cosine", "cross"):
        b, w = model[name]
        base = b + w.item() * target[name]
        assert w.item() > 0
        assert_allclose(scores[name], base)
        for kind in ("second", "gap", "shuffled"):
            x = target["second" if kind == "shuffled" else kind]
            a, u = model[kind, "p"]
            c, v = model[kind, "f"]
            p = expit(a + u.item() * x[:4, None, :, None])
            q = expit(c + v.item() * x[None, 4:, None, :])
            assert_allclose(
                scores[name + "_" + kind],
                base + np.log(2 * (p * q + (1 - p) * (1 - q))),
                atol=1e-12,
            )
    b, w = model["nonlinear"]
    assert_allclose(scores["nonlinear"], b + agreement.interaction(target) @ w)


def test_fit_gate_and_fitted_models_are_independent_of_calibration(monkeypatch):
    n = 19
    z = _synthetic(6 * n)
    original_fit, original_observe = agreement.fit, agreement.observe
    models, limits = [], []

    def record_fit(data, masks):
        assert set(data) == {"half", "complement"}
        model = original_fit(data, masks)
        models.append(model)
        return model

    def observe(main, donors, mask, limit):
        limits.append(limit)
        return original_observe(main, donors, mask, limit)

    monkeypatch.setattr(agreement, "fit", record_fit)
    monkeypatch.setattr(agreement, "observe", observe)
    for trial in range(2):
        if trial:
            z[2 * n : 4 * n] = unit(
                np.random.default_rng(499).normal(size=(2 * n, 14, 16))
            )
        limits.clear()
        rows = list(agreement.run_one(z))
        assert len(rows) == 4 * 2 * 3 * 10
        assert all(r["fa_cov1"] == 0 for r in rows if r["method"] == "oracle")
        # The second highest support among 8*19 external endpoints excludes all but one.
        blocks = np.split(z, 6)
        cuts = [
            np.sort(
                agreement.prepare(blocks[i], blocks[i + 1], np.zeros(n, dtype=bool))[
                    -1
                ].ravel()
            )[-2]
            for i in (0, 2)
        ]
        assert cuts[0] != cuts[1]
        assert_array_equal(limits, [cuts[0]] * 2 + [cuts[1]] * 8)
    for key, (b, w) in models[0].items():
        assert b == models[1][key][0]
        assert_array_equal(w, models[1][key][1])


def test_published_scalar_logistic_controls_match_untransformed_counts():
    folder = Path(__file__).resolve().parents[1] / "results" / "gallery"

    def read(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def key(row):
        return tuple(
            row[k] for k in ("trial", "encoder", "coverage", "method", "denom", "rule")
        )

    before = {key(r): r for r in read("masking.csv")}
    rows = read("agreement.csv")
    assert len(before) == 7680
    assert len(rows) == len({key(r) for r in rows}) == 4800
    common = [r for r in rows if r["method"] in ("cosine", "cross")]
    assert len(common) == 960
    assert sum(r["rule"] == "roc" for r in common) == 320
    for r in common:
        old = before[key(r)]
        assert all(r[k] == old[k] for k in old if k != "threshold")
    for r in rows:
        assert sum(int(r[f"fa_cov{i}"]) for i in range(3)) == int(r["fa"])
        if r["method"] == "oracle":
            assert int(r["fa_cov1"]) == 0
