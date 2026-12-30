"""CPU-only checks for the diagnostic commands and the proposed intervention."""

from pathlib import Path

import pytest
import torch

from face.dynamic_study import exposure, variants
from face.experiments import coefficient, resolve
from face.geometry import (
    centered_alignment,
    graph_panel,
    graph_stats,
    panel_indices,
    vector_stats,
)
from face.gradient_probe import freeze, measure
from face.long_study import config, trial
from face.models import build_model


def test_panel_and_identity_invariant_alignment():
    labels = torch.arange(4).repeat_interleave(5)
    i = panel_indices(labels.tolist(), 4, 4, 812)
    assert len(i) == len(set(i)) == 16
    assert i == panel_indices(labels.tolist(), 4, 4, 812)
    assert torch.equal(labels[i].bincount(), torch.full((4,), 4))
    with pytest.raises(ValueError):
        panel_indices(labels.tolist(), 5, 4, 812)
    z = torch.eye(4)[labels]
    r = vector_stats(z, labels, 2 * z.flip(1))
    assert r["cka_to_a0"] == pytest.approx(1)
    assert r["effective_rank"] == pytest.approx(3)
    assert r["impostor_p999"] == 0 and r["genuine_p05"] == 1
    assert r["top1"] == r["positives_beating_closest_impostor"] == 1
    with pytest.raises(ValueError):
        vector_stats(z, labels, z * 0)
    x = torch.ones_like(z)
    assert centered_alignment(x, z) is None
    assert vector_stats(x, labels, z)["top1"] == 0


def test_graph_decomposition_on_separated_clusters():
    y = torch.arange(4).repeat_interleave(5)
    z = torch.eye(4)[y]
    d = graph_stats(z, y, 0.125)
    assert d["stay1_within_id_rms"] < 1e-12
    assert d["return4"] < 1e-9
    assert d["conditional_kl4"] < 1e-10
    assert sum(d[k] for k in ("leak4", "self4", "other_positive4")) == pytest.approx(1)
    stats = graph_panel(z, y, p=2, k=4, views=5)
    assert stats["leak4_eps0.5"] > stats["leak4_eps0.125"]
    with pytest.raises(ValueError):
        graph_stats(z, torch.arange(20), 0.25)


def test_gradient_probe_preserves_weights_and_has_live_projection():
    cfg = config(Path("example"))
    graphs = {m: trial(cfg, m, 42)["graph"] for m in ("A3", "A5v2", "A6", "A7")}
    graphs["A1"] = resolve(cfg, "A1", 42)["graph"]
    torch.manual_seed(18)
    model = freeze(build_model({**cfg["model"], "backbone": "tiny", "dimension": 16}, 4))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = measure(
        model,
        torch.randn(16, 3, 112, 112),
        torch.arange(4).repeat_interleave(4),
        graphs,
    )
    assert result["A5v2_vs_A3_projection_relative"] > 0
    assert result["A7_vs_A1_projection_relative"] > 0
    assert 1 <= result["a7_effective_neighbors"] <= 3.000001
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_early_decay_has_a_matched_total_weight_control():
    arms = variants(config(Path("example")), 42)
    assert list(arms) == ["A0", "A3", "A3-early", "A5v2", "A5v2-early", "A5v2-weak"]
    g = arms["A5v2-early"]["graph"]
    assert exposure(arms["A0"]) == 0
    assert g["conditional_multiplier"] == 10
    assert coefficient(g, 9, 0, 150) == 0.05
    assert 0 < coefficient(g, 29, 0, 150) < coefficient(g, 10, 0, 150) < 0.05
    assert coefficient(g, 30, 0, 150) == 0
    assert exposure(arms["A5v2-early"]) == pytest.approx(exposure(arms["A5v2-weak"]))
    assert exposure(arms["A5v2-early"]) == pytest.approx(exposure(arms["A3-early"]))
    assert exposure(arms["A5v2"]) > exposure(arms["A5v2-early"])


def test_validation_trace_is_independent_of_training_coefficient(monkeypatch):
    import face.evaluate as evaluation

    gen = torch.Generator().manual_seed(12)
    z = torch.nn.functional.normalize(torch.randn(3000, 16, generator=gen))
    y = torch.arange(300).repeat_interleave(10)
    monkeypatch.setattr(evaluation, "extract", lambda *_: (z, y))
    monkeypatch.setattr(evaluation, "verify", lambda *args, **kwargs: {"val": {"eer": 0.03}})
    model = build_model({"backbone": "tiny", "dimension": 16}, 4)
    cfg = config(Path("example"))
    arms = variants(cfg, 42)

    def check(run):
        return evaluation.validate(model, {"val": None}, run, torch.device("cpu"))

    assert "geometry" not in check(trial(cfg, "A0", 42))
    baseline = check(arms["A0"])
    assert baseline == check(arms["A5v2-early"])
    assert 0 < baseline["geometry"]["leak4_eps0.25"] < 1
    assert 1 < baseline["geometry"]["effective_rank"] <= 16


def test_signal_uses_ratio_of_means_without_one_hop_noise():
    from face.studies.teacher_signal import components

    row = {
        "auxiliary": 1.0,
        "t1/conditional_kl": 1e-8,
        "t2/conditional_kl": 0.1,
        "t3/conditional_kl": 0.0,
        "t4/conditional_kl": 0.0,
        "t1/leak": 0.1,
        "t4/leak": 0.2,
        "t4/first_exit": 0.3,
        "t4/self_mass": 0.1,
        "t4/nonself_positive": 0.7,
    }
    stats = components([row, {**row, "auxiliary": 3.0}])
    assert stats["conditional_share"] == 0.125
    assert stats["return4"] == pytest.approx(0.1)
