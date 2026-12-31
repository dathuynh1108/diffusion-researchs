import numpy as np
import pytest
import torch

from face.metrics import verify
from face.studies.paired_test import _split
from face.studies.verification_errors import Errors, changes, consistent, errors


@pytest.mark.parametrize("tied", [True, False])
def test_development_mask_agrees_with_verification(tied):
    z = torch.randn((36, 8), generator=torch.Generator().manual_seed(75))
    if tied:
        z[:] = 1
    y = torch.arange(12).repeat_interleave(3) + 1400
    outcome = errors(z, _split(y), 0.1)
    point = verify((z, y), fars=[0.1])["operating_points"][0]
    assert outcome.threshold == point["threshold"]
    assert (~outcome.misses).sum() == point["val"]["true_accepts"]
    assert len(outcome.false_accepts) == point["val"]["false_accepts"]
    if tied:
        assert not outcome.false_accepts


def test_paired_counts_preserve_identity_of_errors_and_block_membership():
    within = np.array([True, False, False, True])
    base = Errors(0.3, np.array([True, False, True, False]), {1, 4})
    first = Errors(0.4, np.array([False, True, True, True]), {4, 6})
    second = Errors(0.5, np.array([False, True, False, False]), {6, 7})
    row = changes(first, base, within)
    assert row["shared_misses"] == row["fixed"] == 1
    assert row["reference_misses"] == 2
    assert row["reference_within_block_misses"] == 1
    assert row["regressed"] == 2
    assert row["within_block_regressed"] == row["within_block_fixed"] == 1
    assert (
        row["shared_false_accepts"] == row["fixed_false_accepts"] == row["new_false_accepts"] == 1
    )
    counts = consistent([first, first, second], [base] * 3, within)
    assert counts["missed_every_seed"] == counts["false_accept_every_seed"] == 1
    assert counts["reference_missed_every_seed"] == counts["reference_false_accept_every_seed"] == 2
    assert counts["fixed_every_seed"] == counts["regressed_every_seed"] == 1
    assert counts["within_block_fixed_every_seed"] == 1
    assert counts["within_block_regressed_every_seed"] == 0
