"""Independent control and tail checks for the Part 5 calibration sweep."""

import numpy as np
import pytest

from face.studies import pose_digiface, pose_transfer
from face.studies import transfer_synthetic as trial


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _val():
    rng = np.random.default_rng(811)
    x = rng.normal(size=(90, 8, 16)) + 0.5 + rng.normal(size=(90, 1, 16))
    flip = x + rng.normal(size=x.shape)
    flip[69:] = np.nan
    return _unit(x), _unit(flip)


def _rates(z):
    flat = _unit(z.reshape(-1, 16).astype(float))
    i, j = np.triu_indices(len(flat), 1)
    pairs = (flat @ flat.T)[i, j]
    same = i // 8 == j // 8
    p, n = pairs[same], np.sort(pairs[~same])
    rank = len(n) - np.searchsorted(n, p, side="left")
    return {
        "log_tar": -np.log10(np.clip(1000 * rank / len(n), 0.1, 1)).mean(),
        **{f"roc_{d}": np.mean(p > n[-1 - len(n) // d]) for d in (1000, 10000)},
    }


def test_all_centering_combinations_match_full_unordered_validation_scores():
    val = _val()
    fit, cal = pose_digiface._development(val)
    variants = list(trial._heads(fit, (0.1,)))
    rows = list(trial._screen(val, 42, (0.1,)))
    assert len(rows) == 10
    matrices = {}
    expected_center = _unit(fit[0]).mean(axis=(0, 1, 2))
    for row, (name, a, centered, head) in zip(rows, variants, strict=True):
        assert (row["method"], row["strength"], row["centered"]) == (name, a, centered)
        np.testing.assert_allclose(head.offset, expected_center if centered else 0)
        expected = _rates(head.encode(cal))
        for key, value in expected.items():
            assert row[key] == pytest.approx(value)
        if a:
            if centered:
                np.testing.assert_array_equal(head.matrix, matrices[name])
            else:
                matrices[name] = head.matrix
        else:
            np.testing.assert_array_equal(head.matrix, np.eye(16))


def test_fixed_heads_reproduce_prior_centered_transformations():
    fit, _ = pose_digiface._development(_val())
    original = dict(pose_transfer.heads(*fit, False))
    matched = set()
    for name, a, centered, head in trial._heads(fit, (100, 300)):
        if name == "raw" or (centered and pose_digiface.FIXED.get(name) == a):
            matched.add(name)
            np.testing.assert_array_equal(head.offset, original[name].offset)
            np.testing.assert_array_equal(head.matrix, original[name].matrix)
    assert matched == set(pose_digiface.FIXED)


def test_selection_uses_mean_difference_strict_gate_and_lower_tied_strength():
    rows = [
        {
            "seed": seed,
            "method": method,
            "strength": a,
            "centered": int(method == "center"),
            "log_tar": value,
            "roc_1000": 0.8,
            "roc_10000": 0.6,
        }
        for seed in range(42, 46)
        for method, a, value in (
            ("raw", 0, 0.7),
            ("center", 0, 0.69),
            ("wccn", 0.1, 0.7015),
            ("wccn", 0.01, 0.7015),
            ("augmented", 0.1, 0.71 if seed == 42 else 0.696),
        )
    ]
    means = list(trial._summary(rows))
    best = {r["method"]: r for r in trial._best(means)}
    assert best["wccn"]["strength"] == 0.01
    assert best["wccn"]["above_margin"] == 1
    assert best["augmented"]["above_margin"] == 0
    best["wccn"]["delta_raw"] = 0.001
    assert next(trial._best([best["wccn"]]))["above_margin"] == 0
    with pytest.raises(ValueError, match="coverage"):
        list(trial._summary(rows[:-1]))


def test_reader_only_loads_validation_archive_members(tmp_path, monkeypatch):
    for path in ("multiview/part5", "quality/part5-flip"):
        directory = tmp_path / path
        directory.mkdir(parents=True)
        (directory / "audit.csv").write_text(
            "seed,checkpoint,vectors,flipped\n42,abc,abc,abc\n"
        )
    monkeypatch.setattr(trial.image_train, "sha", lambda _: "abc")
    seen = []

    class Archive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def __getitem__(self, key):
            seen.append(key)
            assert key == "val"
            return np.broadcast_to(np.eye(512, dtype="f")[0], (1000, 8, 512))

    monkeypatch.setattr(np, "load", lambda *args, **kwargs: Archive())
    assert len(trial._validation(tmp_path, 42)) == 2
    assert seen == ["val", "val"]
