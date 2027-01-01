"""Isolation, paired scoring and descriptive spread of channel resplits."""

import numpy as np
import pytest

from face.studies import camera_scores, channel_transfer
from face.studies import channel_resplit as trial


@pytest.mark.parametrize(("panel", "half"), (("muct", 69), ("fei", 50)))
def test_resplits_use_primary_development_only(panel, half, monkeypatch, tmp_path):
    train, val, check = channel_transfer.split(panel)
    dev = np.concatenate((train, val))
    marker = np.arange(len(dev) + len(check), dtype=np.float32)
    marker[check] = np.nan
    shape = (len(marker), 3, 10, 512)
    u = np.broadcast_to(marker[:, None, None, None], shape)
    z = np.broadcast_to(np.eye(512, dtype=np.float32)[0], shape)

    class Archive:
        def __enter__(self):
            return {"z": z, "u11": u}

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(np, "load", lambda *args, **kwargs: Archive())
    _, actual = trial._development(tmp_path, panel, 42)
    np.testing.assert_array_equal(actual[:, 0, 0, 0], dev)
    rng = np.random.default_rng(8104 if panel == "muct" else 8105)
    owners = set()
    for split, a, b in trial._splits(panel):
        np.testing.assert_array_equal(np.r_[a, b], rng.permutation(half * 2))
        assert len(a) == len(b) == half
        assert not np.intersect1d(a, b).size
        assert not np.intersect1d(dev[np.r_[a, b]], check).size
        owners.add(tuple(sorted(a)))
        assert split == len(owners)
    assert len(owners) == 10


def test_frozen_pairing_and_original_only_evaluation(monkeypatch):
    rng = np.random.default_rng(65)
    u = rng.normal(size=(35, 3, 10, 9))
    z = rng.normal(size=u.shape) + 0.2 * u
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    train, val = np.arange(15), np.arange(15, 35)
    z[val, 1:] = u[val, 1:] = np.nan
    monkeypatch.setattr(trial, "_splits", lambda _: [(1, train, val)])
    rows = list(trial._evaluate("fei", 42, z, u))
    assert {(r["method"], r["strength"]) for r in rows} == {
        (method, strength) for method in ("matched", "channel") for strength in (10, 30)
    }
    for row in rows:
        model = channel_transfer.fit(z[train], u[train], row["method"])
        encoded = model.encode(z[val, 0], u[val, 0], row["strength"])
        panel = encoded.reshape(len(val), 2, 5, 9)
        _, scores = camera_scores.evaluate(panel, panel, reps=0)
        for key in ("log_tar", "roc"):
            assert row[key] == pytest.approx(scores["all"][key][0])
        assert row["genuine"] == 25 * len(val)
        assert row["impostors"] == 25 * len(val) * (len(val) - 1)


def test_dense_strict_roc_ties():
    rng = np.random.default_rng(98)
    x = rng.choice([-0.25, 0.25], (25, 10, 16))
    x[:5] = x[0]
    direct = np.einsum("nid,mjd->nmij", x[:, :5], x[:, 5:])
    neg = np.sort(direct[~np.eye(len(x), dtype=bool)].ravel())
    pos = direct[np.arange(len(x)), np.arange(len(x))].ravel()
    ranks = len(neg) - np.searchsorted(neg, pos, side="left")
    scores = trial._rates(x)
    assert scores["roc_tp"] == (pos > neg[-1 - len(neg) // 1000]).sum()
    assert scores["log_tar"] == pytest.approx(
        -np.log10(np.clip(1000 * ranks / len(neg), 0.1, 1)).mean()
    )


def test_four_seed_contrasts_before_split_summary():
    points = [
        {
            "panel": "fei",
            "split": i,
            "seed": seed,
            "method": method,
            "strength": 10,
            "log_tar": 0.5 + ((i - 5) * seed / 1000 if method == "channel" else 0),
            "genuine": 1250,
            "roc_tp": 930 + (2 * seed - 87 if method == "channel" else 0),
        }
        for i in range(1, 11)
        for method in ("matched", "channel")
        for seed in (45, 42, 44, 43)
    ]
    rows = list(trial._effects(points))
    area, roc = trial._summary(rows)
    delta = np.arange(-4, 6) * 43.5 / 1000
    assert area["mean_delta"] == pytest.approx(delta.mean())
    assert area["median_delta"] == pytest.approx(np.median(delta))
    assert area["sd_delta"] == pytest.approx(delta.std(ddof=1))
    assert (area["wins"], area["ties"], area["losses"]) == (5, 1, 4)
    assert roc["ties"] == 10 and roc["wins"] == 0
    with pytest.raises(ValueError, match="paired"):
        list(trial._effects(points + [points[0]]))
    with pytest.raises(ValueError, match="Incomplete"):
        list(trial._summary(rows[:-1]))
