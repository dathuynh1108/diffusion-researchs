import numpy as np
import pytest

from face.studies import channel_transfer as ct
from face.studies import readout
from face.studies import readout_held as held
from face.studies.quality_alignment import _unit


@pytest.mark.parametrize("panel,slot", [("muct", 2), ("fei", "ends")])
def test_held_training_slots_excluded_from_ridge_and_wccn(panel, slot):
    rng = np.random.default_rng(92)
    x = rng.normal(size=(13, 3, 10, 6, 3))
    y = x.reshape(13, 3, 10, -1) @ rng.normal(size=(18, 6))
    train, val = np.arange(0, 13, 2), np.arange(1, 13, 2)
    keep, _, mask = ct.layout(panel, slot)
    dropped = np.setdiff1d(np.arange(10), keep)
    for a in (x, y):
        a[train[:, None], :, dropped] = np.nan
        a[val, 1:] = np.nan
    block = readout.Inputs.build(x, y).block(train, val)
    outputs = dict(held._vectors(block, panel, keep))
    spatial = x[train][:, :, keep].reshape(-1, 18)
    centered = spatial.reshape(-1, 8, 18)
    h = (centered - centered.mean(1, keepdims=True)).reshape(-1, 18)
    raw = y[train][:, :, keep]
    target = (raw - raw.mean(2, keepdims=True)).reshape(-1, 6)
    ridge = 4 * np.sum(h**2) / len(h)
    correction = np.linalg.solve(h.T @ h + ridge * np.eye(18), h.T @ target)
    restored = y - x.reshape(13, 3, 10, -1) @ correction
    u = x.mean(-1)
    for method, values in (
        ("matched", _unit(raw)),
        ("channel", _unit(raw)),
        ("affine", raw),
        ("spatial", restored[train][:, :, keep]),
    ):
        mode = "channel" if method == "channel" else "matched"
        model = ct.fit(values, u[train][:, :, keep], mode)
        query = restored[val, 0] if method == "spatial" else y[val, 0]
        if method in ct.PRIMARY:
            query = _unit(query)
        strength = (
            100 if panel == "muct" else 30 if method in ("affine", "channel") else 10
        )
        expected = model.encode(query, u[val, 0], strength)
        np.testing.assert_allclose(
            ct.pairs(outputs[method], mask), ct.pairs(expected, mask), atol=1e-12
        )
    assert mask.sum() == (8 if panel == "muct" else 9)


def test_summary_counts_seeds_after_averaging_cameras():
    points = [
        {"seed": seed, "held": slot, "method": method, "log_tar": rate}
        for seed in range(42, 46)
        for slot in range(5)
        for method in held.STRENGTHS["muct"]
        for rate in [0.5 if method != "spatial" else 0.6 if slot else 0.0]
    ]
    summary = list(held.summarize("muct", points))
    mean = next(r for r in summary if r["held"] == "mean" and r["method"] == "channel")
    assert mean["spatial_minus"] == pytest.approx(-0.02)
    assert mean["spatial_wins"] == 0
