"""Check the fixed 500+500 scorer on a tiny synthetic panel."""

import numpy as np
import pytest
import torch

from face.metrics import verify
from face.studies.paired_test import _paired_draws, _split
from face.studies.residual_benchmark import held_out_rates


@pytest.mark.parametrize("tied", [True, False])
def test_calibrated_residual_results_match_reference(tied):
    g = torch.Generator().manual_seed(41)
    z = {k: torch.randn((80, 8), generator=g) for k in ("val", "test")}
    if tied:
        for x in z.values():
            x[::3] = x[0].clone()
    labels = torch.arange(8).repeat_interleave(10)
    val, test = _split(labels), _split(labels + 8)
    blocks = np.tile(np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3]), 8)
    samples = _paired_draws(val, test, 9, 101)
    counts, rates = held_out_rates(z, val, test, blocks, samples, "cpu", target=0.02)
    ref = verify((z["val"], labels), (z["test"], labels + 8), fars=[0.02])
    op = ref["operating_points"][0]
    assert counts["threshold"] == op["threshold"]
    assert counts["false_accepts"] == op["test"]["false_accepts"]
    assert counts["true_accepts"] == op["test"]["true_accepts"]
    assert counts["across_genuine"] == 8 * 37
    assert counts["within_genuine"] == 8 * 8
    assert rates["eer"][0] == pytest.approx(ref["test"]["eer"])
    assert rates["tar"][0] == pytest.approx(op["test"]["tar"])
    assert len(rates["tar"]) == 10
    np.testing.assert_allclose(
        rates["tar"], (8 * rates["within_tar"] + 37 * rates["across_tar"]) / 45
    )
