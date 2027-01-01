"""Synthetic checks for frozen FEI transfer and shared-identity bootstrap."""

import numpy as np
import pytest

from face.studies import channel_extra as extra


def test_complete_intersection_preserves_frozen_test_order():
    fit, cal, check = extra.study.split("fei")
    mask = np.ones((200, 14), dtype=bool)
    mask[[fit[0], cal[0], check[1]], -1] = False
    np.testing.assert_array_equal(extra._complete(mask), np.delete(check, 1))
    mask[check[0], 0] = False
    with pytest.raises(ValueError, match="complete"):
        extra._complete(mask)


def test_luma_uses_rgb_and_per_image_absolute_gap():
    # Opposing signs cancel only when taking an explicitly signed mean.
    image = np.zeros((1, 2, 112, 112, 3), np.uint8)
    image[0, 0, :, :56, 0] = 200
    image[0, 1] = image[0, 0, :, ::-1]
    values = extra._photometry(image)
    for region in ("whole", "central"):
        np.testing.assert_allclose(values[region + "_intensity"], 29.9)
        np.testing.assert_allclose(
            values[region + "_left_minus_right"], [[59.8, -59.8]]
        )
        np.testing.assert_allclose(values[region + "_abs_left_minus_right"], 59.8)
        np.testing.assert_allclose(values[region + "_mirror_mae"], 59.8)


def test_owner_pairs_reference_and_all_twenty_combinations():
    rng = np.random.default_rng(906)
    main = extra._unit(rng.normal(size=(4, 10, 8)))
    additional = extra._unit(rng.normal(size=(4, 4, 8)))
    sets = dict(extra._scores(main, additional))
    np.testing.assert_allclose(
        sets["01-10"], extra.study.pairs(main, np.ones((5, 5), bool))
    )
    for offset, name in ((0, "11-12"), (2, "13-14")):
        scores = sets[name]
        expected = np.einsum("iad,jbd->ijab", main, additional[:, offset : offset + 2])
        np.testing.assert_allclose(scores, expected.reshape(4, 4, 20), atol=1e-14)
        counts = extra._counts(scores, 0, 0.5)
        assert counts["genuine"] == 80 and counts["impostors"] == 240
        rate = extra.study.measure(scores, np.ones((1, 4), int), 0, 0.5)
        measured = dict(zip(extra.study.MEASURES, rate[:, 0], strict=True))
        for suffix in ("", "_strict"):
            assert measured["tar" + suffix] == counts["tp" + suffix] / 80
            assert measured["fmr" + suffix] == counts["fa" + suffix] / 240


def test_strict_threshold_ties_are_rejected():
    scores = np.array([[[0.5], [0.55]], [[0.9], [0.7]]])
    counts = extra._counts(scores, 0.5, 0.7)
    assert (counts["tp"], counts["fa"], counts["tp_strict"], counts["fa_strict"]) == (
        1,
        2,
        0,
        1,
    )


def test_interaction_preserves_same_bootstrap_draws_and_seed_order():
    draws = {}
    base = np.random.default_rng(199).normal(size=(4, len(extra.study.MEASURES), 15))
    for label, delta in zip(extra.BLOCKS, [0.01, 0.04, 0.07], strict=True):
        draws[label, "matched"] = base
        draws[label, "channel"] = base + delta
    rows = extra._tables(draws)
    for row in rows["effects"]:
        assert row["positive_seeds"] == 4
        assert row["log_tar_low"] == pytest.approx(row["log_tar_high"])
    (difference,) = [
        r
        for r in rows["drift"]
        if r["method"] == "channel_minus_matched"
        and r["reference"] == "11-12"
        and r["captures"] == "13-14"
    ]
    for k in ("log_tar", "log_tar_low", "log_tar_high"):
        assert difference[k] == pytest.approx(0.03)


@pytest.mark.parametrize("method", ["matched", "channel"])
def test_frozen_refit_cannot_use_new_captures_or_test_records(tmp_path, method):
    rng = np.random.default_rng(8118)
    z = extra._unit(rng.normal(size=(200, 3, 10, 8)))
    u = rng.normal(size=z.shape)
    train, cal, test = extra.study.split("fei")
    base = extra.study.fit(z[train], u[train], method)
    strength = extra.STRENGTH[method]
    check = base.encode(z[cal, 0], u[cal, 0], strength)
    metrics = extra.study.calibrate(extra.study.pairs(check, np.ones((5, 5), bool)))
    row = dict(zip(("val_log_tar", "cut", "strict"), metrics, strict=True))
    row.update(strength=strength, selected=1)
    if method == "channel":
        path = tmp_path / "quality/channel-models/fei-42.npz"
        path.parent.mkdir(parents=True)
        keep = extra.study.layout("fei", None)[0]
        exact = extra.study.fit(z[train][:, :, keep], u[train][:, :, keep], method)
        extra.study.save_model(path, exact, row)
    z[test] = np.nan
    u[test] = np.nan
    _, cut, strict = extra._frozen(tmp_path, 42, method, z, u, row)
    assert (cut, strict) == metrics[1:]
    with pytest.raises(ValueError, match="cutoffs"):
        extra._frozen(tmp_path, 42, method, z, u, {**row, "strict": strict + 0.01})
    with pytest.raises(ValueError, match="strength"):
        extra._frozen(tmp_path, 42, method, z, u, {**row, "strength": 100})
