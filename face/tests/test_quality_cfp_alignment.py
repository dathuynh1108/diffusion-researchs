"""Independent score and conditional-bootstrap checks on toy paired inputs."""

import numpy as np
import pytest

from face.reviews.teacher_study.analysis import cluster_ci, compact_eval
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.studies import quality_cfp_alignment as study


@pytest.fixture
def toy():
    rng = np.random.default_rng(920)
    rotation = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    groups = {"cnn": [], "vit": []}
    for shots in (1, 2, 3, 4):
        z = unit(rng.normal(size=(5, shots, 8)))
        groups["cnn"].append(z)
        groups["vit"].append(z @ rotation.T)
    z = unit(rng.normal(size=(60, 1, 8)) + rng.normal(size=(60, 14, 8)))
    yaw = rng.normal(size=(60, 14))
    panels = {
        "cnn": Panel(z, yaw),
        "vit": Panel(
            unit(z @ rotation.T + rng.normal(size=z.shape) * 0.18), yaw.copy()
        ),
    }
    return groups, panels, rotation


def test_all_slots_include_singletons_and_reflections(toy):
    groups, _, rotation = toy
    fitted, n = study._rotation(groups)
    assert n == 50
    np.testing.assert_allclose(fitted, rotation, atol=1e-12)
    groups["vit"][0] = np.roll(groups["vit"][0], 1, axis=0)
    assert not np.allclose(study._rotation(groups)[0], fitted)


def test_score_mean_cosine_and_unclipped_noncosine():
    x = np.zeros((2, 14, 2))
    x[:, :, 0] = 1
    y = x[:, :, ::-1].copy()
    y[1, :10] *= -1
    result = study._scores(x, y, np.eye(2))
    assert result["score_mean"][0, 0, 1] == 0
    assert result["aligned"][0, 0, 0] == pytest.approx(1)
    assert result["aligned_sqnorm_dot"][0, 0, 0] == pytest.approx(2)
    with pytest.raises(ValueError, match="nonzero"):
        study._scores(x, -x, np.eye(2))


def test_exact_slot_mapping_and_denominators(toy):
    _, panels, rotation = toy
    a, b = panels["cnn"].z, panels["vit"].z
    result = study._scores(a, b, rotation)
    mean = (a + b @ rotation) / 2
    for i, j in ((0, 0), (2, 8), (3, 9)):
        p, f = mean[5, 10 + i], mean[7, j]
        norm = np.linalg.norm(p) * np.linalg.norm(f)
        for method, power in (("aligned", 1), ("aligned_sqnorm_dot", 2)):
            assert result[method][10 * i + j, 5, 7] == pytest.approx(
                p @ f / norm**power
            )


def test_conditional_intervals_and_no_development_use(toy):
    groups, panels, rotation = toy
    reps = 43
    rows, contrasts = study.verify(groups, panels, reps=reps)
    assert len(rows) == 5 and len(contrasts) == 4
    assert all(np.isscalar(v) for row in rows + contrasts for v in row.values())
    assert all(row["rhs"] == "score_mean" for row in contrasts)
    for panel in panels.values():
        panel.z[20:40] = np.nan
    assert study.verify(groups, panels, reps=reps) == (rows, contrasts)
    cal, check = [
        study._scores(panels["cnn"].z[idx], panels["vit"].z[idx], rotation)
        for idx in (slice(20), slice(40, 60))
    ]
    weights, _ = cluster_ci._owner_weights(20, reps, 7513)
    by_name = {row["method"]: row for row in rows}
    for d in (1000, 10000):
        draws = {}
        for name in ("aligned", "score_mean"):
            off = ~np.eye(20, dtype=bool)
            t = np.sort(cal[name][:, off].ravel())[-(15200 // d) - 1]
            assert by_name[name][f"threshold_{d}"] == pytest.approx(t)
            mask = check[name] > t
            fp = mask[:, off].sum(0)
            tp = mask[:, ~off].sum(0)
            fmr = []
            for w in weights:
                pairs = np.outer(w, w)[off]
                fmr.append(fp @ pairs / (pairs.sum() * 40))
            draws[name] = (weights @ tp / 800, np.array(fmr))
            assert by_name[name][f"fixed_fmr_{d}"] == fmr[0]
        row = next(r for r in contrasts if r["lhs"] == "aligned")
        for i, key in enumerate(("fixed_tar", "fixed_fmr")):
            delta = draws["aligned"][i] - draws["score_mean"][i]
            assert row[f"{key}_{d}_delta"] == pytest.approx(delta[0])
            np.testing.assert_allclose(
                [row[f"{key}_{d}_low"], row[f"{key}_{d}_high"]],
                np.quantile(delta[1:], [0.025, 0.975]),
            )
    np.testing.assert_allclose(check["cnn"], compact_eval.scores(panels["cnn"].z[40:]))


def test_stop_on_mismatched_rows(toy, tmp_path):
    groups, panels, _ = toy
    panels["vit"].yaw[0, 0] += 1
    with pytest.raises(ValueError, match="metadata"):
        study.verify(groups, panels)
    groups["vit"][1] = groups["vit"][1][:-1]
    with pytest.raises(ValueError, match="LFW"):
        study._rotation(groups)
    np.savez(
        tmp_path / "block-0000.npz",
        labels=[1],
        slots=[1],
        cnn=np.ones((1, 512)),
        vit=np.ones((2, 512)),
    )
    with pytest.raises(ValueError, match="block"):
        study.run(tmp_path, tmp_path, tmp_path / "reports")
    assert not (tmp_path / "reports").exists()
