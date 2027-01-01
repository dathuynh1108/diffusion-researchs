import numpy as np
import pytest

from face.studies import risk_retention as study


def test_retention_summary_and_comparison():
    # An equal-similarity graph has uniform retention within each identity.
    old = np.tile(np.eye(12).reshape(1, 4, 3, 12), (2, 1, 1, 1))
    random = np.random.default_rng(124).normal(size=old.shape)
    baseline, raw = study.summarize(old)
    changed, alt = study.summarize(random)
    assert baseline["kl4"] == pytest.approx(baseline["flat_kl4"], abs=1e-12)
    assert changed["max_abs_flat_stay"] < 1e-12
    result = study.compare(2, 44, "A0", (old, random))
    assert result["batches"] == 2
    assert result["cohort"] == 2
    assert result["seen_m4"] == baseline["m4"]
    assert result["photo_median_kl4"] == changed["median_kl4"]
    gap, flat = alt - raw
    assert result["reduced_batches"] == int((flat < gap).sum())
    assert result["retained"] == pytest.approx(flat.mean() / gap.mean())
