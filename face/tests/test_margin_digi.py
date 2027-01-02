"""CPU checks for the validation-only Graph512 margin screen."""

import numpy as np
import pytest
import torch

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import margin_digi as study
from face.studies import margin_geometry, quality_train
from face.studies.quality_alignment import _unit


def test_uneven_chunks_replay_full_batch_arcface(monkeypatch):
    rng = np.random.default_rng(435)
    n, d = 7, 11
    monkeypatch.setattr(quality_train, "OWNERS", n)
    monkeypatch.setattr(quality_train, "WIDTH", d)
    graph = CompactHead(np.eye(d), rng.normal(size=d) * 0.01)
    train = _unit(rng.normal(size=(n, 32, d)))
    extra = _unit(rng.normal(size=(n, 8, d)))
    centers = _unit(study.image_verify._panel(graph.encode(train), 32).mean(1))
    x = torch.from_numpy(graph.encode(extra))
    tables = margin_geometry.tables(centers)
    delta, _, stats = study.fit(x, centers, tables["fixed"], chunk=17)
    reference, history = quality_train._arc(graph, train, extra)
    np.testing.assert_allclose(delta.numpy(), reference, atol=1e-6, rtol=0)
    np.testing.assert_allclose([stats[f"ce_{t}"] for t in range(4)], history, atol=1e-5)
    assert stats["step_norm"] <= 0.12 + 1e-5
    moved, grad, _ = study.fit(x, centers, tables["two"], chunk=17)
    single, grad_full, _ = study.fit(x, centers, tables["two"])
    torch.testing.assert_close(moved, single)
    torch.testing.assert_close(grad, grad_full)
    assert not torch.allclose(moved, delta)


def test_only_validation_is_loaded_and_hash_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "WIDTH", 2)
    monkeypatch.setattr(study, "REPORT", tmp_path)
    directory = tmp_path / "multiview/part5"
    directory.mkdir(parents=True)
    path = directory / "seed-42.npz"
    values = np.ones((1000, 8, 2), dtype=np.float32)
    # Access to the object array would fail under allow_pickle=False.
    np.savez(path, val=values, test=np.array([None], dtype=object))
    audit = tmp_path / "camera/part5/audit.csv"
    audit.parent.mkdir(parents=True)
    audit.write_text(f"seed,vectors\n42,{study.image_train.sha(path)}\n")
    np.testing.assert_array_equal(study._validation(tmp_path, "part5", 42), values)
    np.savez(path, val=values * 2)
    with pytest.raises(ValueError, match="hash mismatch"):
        study._validation(tmp_path, "part5", 42)


def test_validation_ranks_match_exhaustive_unordered_pairs():
    rng = np.random.default_rng(838)
    centers = rng.normal(size=(40, 1, 24))
    x = _unit(centers + rng.normal(size=(40, 8, 24)) * 0.6)
    scores = study._rates(x)
    flat = x.reshape(-1, x.shape[2])
    i, j = np.triu_indices(len(flat), 1)
    genuine = i // 8 == j // 8
    similarities = (flat @ flat.T)[i, j]
    neg = np.sort(similarities[~genuine])
    ranks = len(neg) - np.searchsorted(neg, similarities[genuine])
    expected = -np.log10(np.clip(1000 * ranks / len(neg), 0.1, 1))
    assert scores["log_tar"] == pytest.approx(expected.mean())
    for denominator in (1000, 10000):
        assert scores[f"roc_{denominator}"] == pytest.approx(
            (ranks <= len(neg) // denominator).mean()
        )
