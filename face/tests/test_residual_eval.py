"""CPU-only checks of single-cohort recalibration and residual-study provenance."""

import hashlib
import json
from itertools import combinations

import numpy as np
import pytest
import torch

from face.graph import log_affinity, powers, transition
from face.metrics import verify
from face.residual_study import config, variants
from face.studies.paired_test import _scores, _split
from face.studies.residual_eval import (
    FAR,
    checkpoints,
    samples_for,
    score_model,
    summaries,
    weight_audit,
)
from face.studies.score import TRAINING


def test_same_split_recalibration_matches_expanded_weighted_pairs():
    generator = torch.Generator().manual_seed(122)
    z = torch.randn(80, 16, dtype=torch.float64, generator=generator)
    labels = torch.arange(8).repeat_interleave(10)
    blocks = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3]).repeat(8, 1)
    z += torch.randn(8, 16, dtype=z.dtype, generator=generator)[labels] * 0.9
    split = _split(labels)
    samples = samples_for(split, 30)
    counts, curves = score_model(z, blocks, split, samples, "cpu")
    ref = verify((z, labels), fars=[FAR], min_false_accepts=1)
    point = ref["operating_points"][0]
    assert curves["eer"][0] == pytest.approx(ref["val"]["eer"])
    assert counts["threshold"] == point["threshold"]
    assert counts["true_accepts"] == point["val"]["true_accepts"]
    assert counts["false_accepts"] == point["val"]["false_accepts"]
    assert counts["within_genuine"] == 64 and counts["across_genuine"] == 296
    assert counts["within_misses"] + counts["across_misses"] == counts["misses"]
    neg, genuine = _scores(z, split)
    i, j = np.nonzero(np.isfinite(neg))
    left, right = split["genuine"]
    same = blocks.numpy().ravel()[left] == blocks.numpy().ravel()[right]
    cuts = []
    for d, (w, _, n_neg) in enumerate(samples):
        expanded = np.repeat(neg[i, j], w[labels.numpy()[i]] * w[labels.numpy()[j]])
        cut = np.sort(expanded)[int(n_neg * FAR)]
        cuts.append(cut)
        for metric, mask in (
            ("tar", np.ones_like(same)),
            ("within_tar", same),
            ("across_tar", ~same),
        ):
            values = np.repeat(genuine[mask], w[labels.numpy()[left[mask]]])
            assert curves[metric][d] == pytest.approx((values < cut).mean())
    assert len(set(cuts)) > 1


def test_reject_entire_boundary_tie_with_valid_within_person_variance():
    # All identities have the same ten vectors. The duplicate impostors
    # at cosine one outnumber the 0.1% false-accept budget in every draw.
    z = torch.eye(10, dtype=torch.float64).repeat(8, 1)
    blocks = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3]).repeat(8, 1)
    split = _split(torch.arange(8).repeat_interleave(10))
    counts, curves = score_model(z, blocks, split, samples_for(split, 12), "cpu")
    assert counts["threshold"] > 1
    assert counts["false_accepts"] == counts["true_accepts"] == 0
    assert not curves["tar"].any()
    assert not curves["tar_gap"].any()
    assert counts["pair_weight_tv"] is None
    assert counts["cosine_across_share"] is None
    assert counts["residual_across_share"] is None


def test_weight_audit_matches_unordered_pairs_of_production_walks():
    z = torch.randn(2, 10, 7, dtype=torch.double, generator=torch.Generator().manual_seed(22))
    blocks = torch.tensor([[3, 0, 0, 2, 1, 2, 3, 0, 1, 1], [0, 0, 0, 1, 1, 1, 2, 2, 3, 3]])
    result = weight_audit(z, blocks)
    rows = []
    i, j = torch.triu_indices(8, 8, offset=1)
    for x, b in zip(z, blocks, strict=True):
        for subset in combinations(range(10), 8):
            ids = list(subset)
            one = transition(log_affinity(x[ids], 0.25))
            targets = []
            for mat in powers(one, [2, 3, 4]).values():
                m = mat.clone().fill_diagonal_(0)
                targets.append(m / m.sum(1, keepdim=True))
            uniform = torch.ones_like(one).fill_diagonal_(0) / 7
            delta = torch.stack([sum(targets) / 3, uniform]) - one
            w = delta.masked_fill(delta <= 1e-7, 0)
            rows.append(torch.vstack([w[:, i, j] + w[:, j, i], b[ids][i] != b[ids][j]]))
    multi, simple, across = torch.cat(rows, dim=1)
    multi = multi / multi.sum()
    simple = simple / simple.sum()
    assert result["residual_across_share"] == pytest.approx(float(multi @ across))
    assert result["cosine_across_share"] == pytest.approx(float(simple @ across))
    assert result["pair_weight_tv"] == pytest.approx(float((multi - simple).abs().sum() / 2))


def test_paired_intervals_preserve_draw_order():
    baseline = np.array([0.5, 0.4, 0.6, 0.7])
    results = {
        "A0": ({}, {"tar": baseline}),
        "Residual": ({}, {"tar": baseline + 0.05}),
        "Cosine": ({}, {"tar": baseline - 0.1}),
    }
    metrics, paired = summaries(results, 42, 30)
    assert len(metrics) == 3
    for row, expected in zip(paired, [0.05, -0.1, 0.15], strict=True):
        assert row["draws"] == 3
        for k in ("delta", "ci95_low", "ci95_high"):
            assert row[k] == pytest.approx(expected)


@pytest.mark.parametrize("tamper", ["prefix", "config", "fingerprints", "warmup"])
def test_reject_mixed_arms(tmp_path, tamper):
    prefix = tmp_path / "warmup" / "seed-42"
    prefix.mkdir(parents=True)
    (prefix / "last.pt").write_bytes(b"shared")
    marker = {"epochs": 2, "sha256": hashlib.sha256(b"shared").hexdigest()}
    (prefix / "ready.json").write_text(json.dumps(marker))
    plans = variants(config(tmp_path / "old_data"), 42)
    for m, cfg in plans.items():
        directory = tmp_path / m / "seed-42"
        directory.mkdir(parents=True)
        run = {
            "config": cfg,
            "fingerprints": TRAINING,
            "shared_arcface_prefix": marker,
            "amp_enabled": True,
            "world_size": 1,
        }
        if m == "A0":
            (prefix / "run.json").write_text(json.dumps(run))
        (directory / "run.json").write_text(json.dumps(run))
    assert len(checkpoints(tmp_path, tmp_path / "new_data", 42)) == 3
    path = tmp_path / "Cosine" / "seed-42" / "run.json"
    broken = json.loads(path.read_text())
    if tamper == "prefix":
        broken["shared_arcface_prefix"]["sha256"] = "wrong"
    elif tamper == "config":
        broken["config"]["graph"]["beta"] = 0
    elif tamper == "fingerprints":
        broken["fingerprints"]["val"] = "wrong"
    else:
        (prefix / "last.pt").write_bytes(b"changed")
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        checkpoints(tmp_path, tmp_path / "new_data", 42)
