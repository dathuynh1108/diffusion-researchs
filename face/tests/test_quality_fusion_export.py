"""Synthetic CPU checks of row alignment, inverse-radius scores, and timings."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import quality_fusion_export as export


def test_packaged_models_and_unclipped_scores(monkeypatch, tmp_path):
    x = torch.eye(512)[:16].clone()
    x[1] = x[0]
    maps = np.repeat(np.eye(512)[None], 4, axis=0)
    maps[-1, :2, :2] = [[0, 1], [-1, 0]]
    head = CompactHead(np.eye(512), np.zeros(512))
    models = [nn.Identity() for _ in export.SEEDS]
    refs = [x.numpy()] * 4
    monkeypatch.setattr(export.quality_study, "head", lambda *args: head)
    monkeypatch.setattr(export, "_maps", lambda *args: (maps, "digest"))
    monkeypatch.setattr(export, "_inputs", lambda *args: (models, x, refs, refs, []))
    out = tmp_path / "export"
    audit = export.run(tmp_path, out)
    assert {p.name for p in out.iterdir()} == {
        "audit.json",
        export.SINGLE,
        export.FUSION,
    }
    assert json.loads((out / "audit.json").read_text()) == audit
    assert audit["fusion"]["model_sha256"] == export.image_train.sha(
        out / export.FUSION
    )
    assert audit["pairs"] == 120
    assert audit["fusion"]["c_over_r2"]["vs_cpu_numpy"]["max_dot_error"] < 1e-6
    fused = torch.jit.load(str(out / export.FUSION))
    unit = fused(x)
    weighted = fused.c_over_r2(x)
    torch.testing.assert_close(unit[0, :2], torch.tensor([3.0, 1.0]) / np.sqrt(10))
    torch.testing.assert_close(weighted[0, :2], torch.tensor([1.2, 0.4]))
    torch.testing.assert_close(weighted[2:], x[2:])
    assert (weighted[0] @ weighted[1]).item() == pytest.approx(1.6)
    with pytest.raises(FileExistsError):
        export.run(tmp_path, out)


def test_script_rejects_cancelled_and_invalid_rows():
    rotations = np.repeat(np.eye(2)[None], 4, axis=0)
    rotations[2:, 1, 1] = -1
    model = torch.jit.script(
        export.Fusion([nn.Identity() for _ in range(4)], rotations)
    )
    for method in (model.forward, model.c_over_r2):
        with pytest.raises(torch.jit.Error, match="nonzero mean"):
            method(torch.eye(2))
        with pytest.raises(torch.jit.Error, match="finite unit"):
            method(torch.zeros(1, 2))
        with pytest.raises(torch.jit.Error, match="finite unit"):
            method(torch.full((1, 2), torch.nan))


def test_rotations_replay_training_rows_in_seed_order(tmp_path, monkeypatch):
    shape = (4, 3, 4)
    monkeypatch.setattr(export.quality_alignment, "_TRAIN", shape)
    for name in ("graph_full/fit", "quality/models", "quality/maps"):
        (tmp_path / name).mkdir(parents=True)
    rng = np.random.default_rng(42)
    head = CompactHead(np.eye(4), np.zeros(4))
    heads = dict.fromkeys(export.SEEDS, head)
    rows, hashes = [], ["seed,train"]
    for seed in export.SEEDS:
        z = head.encode(rng.normal(size=shape))
        path = tmp_path / "graph_full/fit" / f"seed-{seed}.npy"
        np.save(path, z)
        hashes.append(f"{seed},{export.image_train.sha(path)}")
        rows.append(head.encode(z))
    (tmp_path / "quality/models/fit.csv").write_text("\n".join(hashes))
    path = tmp_path / "quality/maps/graph.npy"
    rotations = export.quality_alignment.fit(rows)
    np.save(path, rotations)
    checked, digest = export._maps(tmp_path, heads)
    np.testing.assert_array_equal(checked, rotations)
    assert digest == export.image_train.sha(path)
    np.save(path, rotations[[0, 3, 2, 1]])
    with pytest.raises(ValueError, match="seed order"):
        export._maps(tmp_path, heads)


def test_warmup_excluded_and_order_balanced(monkeypatch):
    calls = []
    # Four slow warm-up calls followed by eight timed forwards per batch.
    durations = ([50] * 4 + [1] * 8) * 2
    ticks = iter(np.cumsum([tick * 1_000_000 for dt in durations for tick in (0, dt)]))
    monkeypatch.setattr(export, "perf_counter_ns", lambda: next(ticks))

    def record(k):
        return lambda x: calls.append((k, len(x), x.data_ptr()))

    x = torch.eye(16)
    result = export._benchmark(record("A"), record("B"), x, warmup=2, trials=4)
    assert calls == [(k, n, x.data_ptr()) for n in (1, 16) for k in "ABBA" * 3]
    for batch in ("batch_1", "batch_16"):
        assert result[batch]["single_ms"]["median"] == 1
        assert result[batch]["fusion_ms"]["median"] == 1
        assert result[batch]["paired_ratio"]["median"] == 1
