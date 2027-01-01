"""Compare transferred additive decisions with dense synthetic image pairs."""

import numpy as np
import pytest

from face.studies import quality_ablation, quality_mirror
from face.studies import quality_additive_risk as risk


def test_additive_counts_against_dense_unordered_pairs():
    rng = np.random.default_rng(135)

    def panel(n):
        x = rng.normal(size=(n, 5, 16))
        return x, x + rng.normal(size=x.shape)

    val, test = panel(39), panel(41)
    d, r = quality_mirror.geometry(*val)
    _, cuts = quality_ablation.additive(
        d * r, r, np.minimum, 2, np.ones((1, len(d)), dtype=int)
    )
    floor = np.quantile(r, 0.1)
    x, flip = (z / np.linalg.norm(z, axis=-1, keepdims=True) for z in test)
    c = ((x + flip) / 2).reshape(-1, 16)
    q = np.linalg.norm(c, axis=1)
    unit = c / q[:, None]
    i, j = np.triu_indices(len(q), 1)
    genuine = i // 5 == j // 5
    scores = (unit @ unit.T)[i, j] + 2 * (1 - np.minimum(q[i], q[j]))
    assert min(cuts) < 1 < max(cuts)
    point = {}
    for denom, cut in zip((1000, 10000), cuts, strict=True):
        point[f"threshold_{denom}"] = cut
        point[f"tar_{denom}"] = (scores[genuine] > cut).mean()
        point[f"far_{denom}"] = (scores[~genuine] > cut).mean()

    rows = list(risk.evaluate(42, val, test, 2, point))
    assert len(rows) == 2 * 2 * 4
    for row in rows:
        assert row["cal_q10"] == floor
        if row["split"] == "cal":
            if row["stratum"] == "all":
                assert row["fa"] == row["impostors"] // row["denominator"]
            continue
        assert row["low_images"] == (q < floor).sum()
        group = {
            "neither": (q[i] >= floor) & (q[j] >= floor),
            "one_low": (q[i] < floor) ^ (q[j] < floor),
            "both_low": (q[i] < floor) & (q[j] < floor),
            "all": np.ones(len(i), dtype=bool),
        }[row["stratum"]]
        accepted = scores > row["threshold"]
        for truth, total, hits, rate in (
            (genuine, "genuine", "tp", "tar"),
            (~genuine, "impostors", "fa", "fmr"),
        ):
            n = (truth & group).sum()
            count = (truth & accepted & group).sum()
            assert row[total] == n and row[hits] == count
            assert row[rate] == (count / n if n else "")
        errors = (~genuine & accepted).sum()
        assert row["fa_share"] == (row["fa"] / errors if errors else "")


def test_ties_and_published_rate_checks():
    x = np.ones((40, 5, 1))
    point = {
        "threshold_1000": 1,
        "threshold_10000": 1,
        "tar_1000": 0,
        "tar_10000": 0,
        "far_1000": 0,
        "far_10000": 0,
    }

    def evaluate(**change):
        return list(risk.evaluate(42, (x, x), (x, x), 2, {**point, **change}))

    for row in evaluate():
        assert row["low_images"] == row["fa"] == row["tp"] == 0
        assert row["fa_share"] == ""
        if row["stratum"] in ("one_low", "both_low"):
            assert row["tar"] == row["fmr"] == ""
    with pytest.raises(ValueError, match="calibration impostor"):
        evaluate(threshold_1000=0.9)
    with pytest.raises(ValueError, match="scores.csv"):
        evaluate(far_10000=1e-4)
    with pytest.raises(ValueError, match="scores.csv"):
        evaluate(tar_1000=0.01)


def test_replay_selected_coefficient_and_check_tie_break(tmp_path):
    (tmp_path / "scores.csv").write_text(
        "seed,method,threshold_1000\n43,add_min,0.3\n42,add_min,0.7\n"
    )
    screen = tmp_path / "screen.csv"
    header = "seed,method,coefficient,val_log_tar,selected\n42,add_product,1,1,1\n"
    screen.write_text(header + "42,add_min,4,0.9,0\n42,add_min,2,0.9,1\n")
    coefficient, point = risk._selected(tmp_path, 42)
    assert coefficient == 2 and float(point["threshold_1000"]) == 0.7
    screen.write_text(header + "42,add_min,4,0.9,1\n42,add_min,2,0.9,0\n")
    with pytest.raises(ValueError, match="selection"):
        risk._selected(tmp_path, 42)
