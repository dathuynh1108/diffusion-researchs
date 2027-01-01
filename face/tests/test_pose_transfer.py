import numpy as np
import pytest

from face.studies import metric_head, pose_components, pose_parity, pose_transfer
from face.studies.quality_alignment import _unit


def test_component_and_augmentation_identities():
    x, flip = _unit(np.random.default_rng(7).normal(size=(2, 11, 2, 5, 14)))
    blocks = pose_components.components(x)
    np.testing.assert_allclose(
        blocks.sum(0), metric_head._within(x.reshape(11, 10, 14)), atol=1e-12
    )
    np.testing.assert_allclose(
        pose_components.components(x[:, ::-1]), blocks, atol=1e-12
    )
    for both in (False, True):
        scatters = {key: s for key, _, s in pose_parity.scatters(x, flip, both)}
        np.testing.assert_allclose(
            pose_transfer.flipped_scatter(x, flip), scatters["augmented"], atol=1e-12
        )
        models = dict(pose_transfer.heads(x, flip, both))
        assert len(models) == 6
        assert np.linalg.matrix_rank(models["augmented"].matrix) == 14
        assert all(np.trace(s) == pytest.approx(1) for s in scatters.values())
        z = pose_parity.head_inputs(x, flip, both)
        if both:
            np.testing.assert_allclose(z, pose_parity.head_inputs(flip, x, both))
        else:
            np.testing.assert_allclose(z, x)


def test_middle_exact_order_and_tail_with_independent_threshold():
    raw = _unit(np.random.default_rng(43).normal(size=(16, 3, 5, 18)))
    s = pose_transfer.score_sets(raw[:, :2], raw[:, 2])
    np.testing.assert_allclose(
        s,
        np.einsum("iack,jbk->ijacb", raw[:, :2], raw[:, 2]).reshape(16, 16, 50),
        atol=1e-14,
    )
    w = np.ones((1, 16), dtype=int)
    cut = 0.61
    points, arr = pose_transfer.evaluate(s, w, cut)
    same = np.eye(16, dtype=bool)
    genuine = s[same].ravel()
    imp = s[~same].ravel()
    ranks = np.array([np.sum(imp >= v) for v in genuine])
    assert np.mean(genuine > cut) == pytest.approx(arr[1, 0])
    assert np.mean(imp > cut) == pytest.approx(arr[2, 0])
    assert np.mean(
        -np.log10(np.clip(1000 * ranks / len(imp), 0.1, 1))
    ) == pytest.approx(arr[0, 0])
    matched = s[same].reshape(-1, 5, 5).diagonal(axis1=1, axis2=2)
    assert np.mean(matched > cut) == pytest.approx(points["same_tar"])
    with pytest.raises(ValueError):
        pose_transfer.score_sets(raw[:, :2], raw[:-1, 2])


def test_permutation_changes_axes_not_spectrum_of_odd_term():
    x = _unit(np.random.default_rng(1).normal(size=(8, 2, 5, 12)))
    a, b = (pose_transfer.flipped_scatter(x, -x, shuffle) for shuffle in (False, True))
    assert not np.allclose(a, b)
    np.testing.assert_allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(b), atol=1e-12)


def test_unmatched_permutation_preserves_joint_but_changes_mean():
    from face.studies import pose_mechanism

    x, flip = _unit(np.random.default_rng(2).normal(size=(2, 8, 2, 5, 12)))
    before = dict(pose_mechanism.blocks(x, flip))
    after = dict(pose_mechanism.blocks(x, flip[:, :, ::-1]))
    for k in ("joint", "separate", "original"):
        np.testing.assert_allclose(before[k], after[k], atol=1e-12)
    assert not np.allclose(before["mean"], after["mean"])
    # Replacing the odd covariance with the same energy in every dimension.
    assert np.trace(before["isotropic"]) == pytest.approx(np.trace(before["joint"]))


def test_intrusion_uses_corresponding_query_and_camera_pair():
    from face.studies import pose_intrusions

    x = _unit(np.random.default_rng(4).normal(size=(13, 3, 5, 12)))
    scores = pose_transfer.score_sets(x[:, :2], None)
    for name, ix in pose_intrusions.competitors(x[:, 2], 3):
        actual = pose_intrusions.margins(scores, ix)
        for i in range(len(x)):
            for k in range(25):
                others = (
                    set(range(len(x))) - {i}
                    if ix is None
                    else set(ix[i, :, k % ix.shape[2]].tolist())
                )
                assert i not in others
                assert len(others) == (12 if name == "all" else 3)
                if name == "view":
                    a, b = divmod(k, 5)
                    expected = sorted(
                        set(range(13)) - {i}, key=lambda j: x[i, 2, a] @ x[j, 2, b]
                    )[-3:]
                    assert others == set(expected)
                assert actual[i, k] == pytest.approx(
                    scores[i, i, k] - max(scores[i, j, k] for j in others)
                )


def test_held_camera_is_absent_on_both_sides_of_calibration():
    from face.studies.pose_unseen import masks

    covered = np.zeros((5, 5), int)
    for held in range(5):
        seen, unseen = masks(held)
        assert seen.sum() == 12 and unseen.sum() == 8
        assert not np.any(seen & unseen)
        assert not seen.reshape(5, 5)[held].any()
        assert not seen.reshape(5, 5)[:, held].any()
        assert not unseen.reshape(5, 5).diagonal().any()
        covered += unseen.reshape(5, 5)
    np.testing.assert_array_equal(covered, 2 * (1 - np.eye(5)))
