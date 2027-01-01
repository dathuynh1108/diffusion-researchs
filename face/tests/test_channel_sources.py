import numpy as np
import pytest

from face.studies import channel_sources as sources
from face.studies import channel_transfer as ct


@pytest.fixture
def views():
    return np.random.default_rng(831).normal(size=(9, 3, 10, 7))


def test_channel_component_and_identity_controls(views):
    z = np.tanh(views)
    for panel in ("muct", "fei"):
        variants = {name: B for name, _, B in sources.alternatives(z, views, panel)}
        np.testing.assert_allclose(
            variants["channel"], ct.regression(z, views, "channel")
        )
        np.testing.assert_allclose(variants["self"], ct.regression(z, z, "channel"))
        np.testing.assert_array_equal(variants["matched"], np.zeros((7, 7)))
        assert ("adjacent" in variants) == (panel == "fei")
        assert ("camera" in variants) == (panel == "muct")


def test_variation_partition(views):
    diff = sources.differences
    np.testing.assert_allclose(
        diff(views, "condition") + diff(views, "interaction"),
        diff(views, "channel"),
        atol=1e-12,
    )
    np.testing.assert_allclose(diff(views, "interaction").mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(diff(views, "light").sum(2), 0, atol=1e-12)
    np.testing.assert_allclose(diff(views, "camera").sum(3), 0, atol=1e-12)
    assert diff(views, "adjacent").shape == (9, 3, 9, 7)
    with pytest.raises(ValueError):
        diff(views, "bad")
