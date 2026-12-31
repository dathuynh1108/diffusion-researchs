"""Hold the endpoint gate and symmetric degree scale fixed as depth changes."""

import csv
from pathlib import Path

import numpy as np
import pytest

from face.studies.connectivity import edges
from face.studies.routing_depth import scores


@pytest.mark.parametrize("include", [True, False])
def test_closed_forms_against_dense_transitions(include):
    rng = np.random.default_rng(270)
    q, r = (rng.normal(size=(n, 12)) for n in (8, 20))
    for x in (q, r):
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    w, g, _ = edges(q, r, 5)
    ref_degree = g.sum(1) + (w.sum(0) if include else 0)
    entry = w / w.sum(1, keepdims=True)
    jump = g / ref_degree[:, None]
    exit_links = w.T / ref_degree[:, None]
    matrices, _ = scores(q, r, 5)
    suffix = "sym" if include else "static"
    for depth, transition in ((2, entry @ exit_links), (3, entry @ jump @ exit_links)):
        np.testing.assert_allclose(
            matrices[f"h{depth}_{suffix}"], np.sqrt(transition * transition.T), atol=1e-13
        )
    if not include:
        subset = scores(q[:3], r, 5)[0]
        for key in ("h2_static", "h3_static"):
            np.testing.assert_allclose(matrices[key][:3, :3], subset[key], atol=1e-13)


def test_frozen_scores_and_budget_unchanged_in_posthoc_depth_test():
    root = Path(__file__).resolve().parents[1] / "reviews" / "routing"

    def read(folder):
        with (root / folder / "panels.csv").open(encoding="utf8") as f:
            return {(r["panel"], r["pool"], r["method"]): r for r in csv.DictReader(f)}

    base, depth = read("cpu"), read("depth")
    assert len(depth) == len(base) == 180
    for key, row in depth.items():
        if key in base:
            assert row == base[key]
        assert row["matched_false_accepts"] == base[key[0], key[1], "cosine"]["accepted_impostor"]
