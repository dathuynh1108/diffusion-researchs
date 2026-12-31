"""CPU invariants for the paired single-update transfer experiment."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from face.models import build_model
from face.studies import transfer_trial as trial


def test_episodes_repeat_exactly_and_keep_identities_and_views_disjoint():
    draws = list(trial.episodes())
    assert len(draws) == trial.EPISODES == 18
    for split, views, available, identities in ((0, 32, 32, 1400), (1, 8, 10, 300)):
        indices = np.stack([episode[split] for episode in draws])
        assert indices.shape == (18, 16, views)
        np.testing.assert_array_equal(indices, [episode[split] for episode in trial.episodes()])
        assert indices.min() >= 0 and indices.max() < identities * available
        groups = indices // available
        assert np.all(groups == groups[:, :, :1])
        assert np.unique(groups[:, :, 0]).size == 18 * 16
        # In train this covers endpoints, both support draws and withheld views.
        assert np.unique(indices).size == indices.size


def test_hard_pairs_and_signed_margins_against_exhaustive_search():
    rng = torch.Generator().manual_seed(79)
    z = torch.nn.functional.normalize(torch.randn(24, 9, generator=rng), dim=1)
    positive, negative = trial.hard_pairs(z)
    observed = trial.margins(z, (positive, negative))
    assert observed.dtype == torch.float64
    for i, anchor in enumerate(z.double()):
        scores = [anchor.dot(other).item() for other in z.double()]
        genuine = [j for j in range(len(z)) if i != j and i // 8 == j // 8]
        impostors = [j for j in range(len(z)) if i // 8 != j // 8]
        p = min(genuine, key=scores.__getitem__)
        n = max(impostors, key=scores.__getitem__)
        assert (positive[i].item(), negative[i].item()) == (p, n)
        assert observed[i].item() == pytest.approx(scores[p] - scores[n], abs=1e-12)

    # A self-match can otherwise slip through on a tied row.
    ties = torch.ones(16, 1)
    p, n = trial.hard_pairs(ties)
    assert p.tolist() == [1] + [0] * 7 + [9] + [8] * 7
    assert n.tolist() == [8] * 8 + [0] * 8
    assert torch.count_nonzero(trial.margins(ties, (p, n))) == 0


def _records():
    for stage in trial.SNAPSHOTS:
        for episode in range(trial.EPISODES):
            for method in trial.METHODS:
                # Mixed signs and exact ties for h3 versus hard.
                value = {"hard": 1, "centroid": 3, "h3": episode % 3}.get(method, 0)
                yield {
                    "stage": stage,
                    "episode": episode,
                    "method": method,
                    "delta_development": stage * value,
                    "delta_withheld": -value,
                    "delta_endpoint_remine": 2 * value,
                }


def test_contrasts_report_method_minus_control_for_every_stage_and_arm():
    rows = trial.summary(list(_records()))
    contrasts = {(r["stage"], r["method"], r["control"]): r for r in rows}
    assert len(rows) == len(contrasts)
    assert set(contrasts) == {
        (stage, method, control)
        for stage in (2, 30, 77)
        for method in trial.METHODS
        for control in ("A0", "hard", "centroid")
        if method != control
    }
    for stage in trial.SNAPSHOTS:
        hard = contrasts[stage, "hard", "centroid"]
        assert hard["delta_development"] == hard["dev_low"] == hard["dev_high"] == -2 * stage
        assert hard["positive_episodes"] == 0
        assert hard["delta_withheld"] == 2
        assert hard["delta_endpoint_remine"] == -4
        assert contrasts[stage, "centroid", "hard"]["positive_episodes"] == trial.EPISODES
        tied = contrasts[stage, "h3", "hard"]
        assert tied["delta_development"] == 0
        assert tied["positive_episodes"] == trial.EPISODES // 3
        assert tied["dev_low"] < 0 < tied["dev_high"]


@pytest.mark.parametrize("duplicate", [False, True])
def test_contrasts_reject_missing_or_duplicated_episodes(duplicate):
    records = list(_records())
    if duplicate:
        records[-1]["episode"] = trial.EPISODES - 2
    else:
        records.pop()
    with pytest.raises(ValueError, match="Missing episode"):
        trial.summary(records)


def test_cpu_restore_resets_bn_head_gradients_and_momentum_for_every_arm():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model = build_model({"backbone": "tiny", "dimension": 8}, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.023, momentum=0.9, weight_decay=0.001)
        images = torch.randn(8, 3, 16, 16)
        labels = torch.arange(4).repeat_interleave(2)
        _, loss = model(images, labels)
        loss.backward()
        opt.step()
    snapshot = deepcopy(
        {
            "encoder": model.encoder.state_dict(),
            "head": model.head.state_dict(),
            "optimizer": opt.state_dict(),
        }
    )
    original = deepcopy(snapshot)
    for device in ("cpu", torch.device("cpu")):
        with torch.no_grad():
            for tensor in model.state_dict().values():
                tensor.zero_()
        resumed = trial.restore(model, snapshot, device)
        assert all(p.grad is None for p in model.parameters())
        torch.testing.assert_close(model.encoder.state_dict(), original["encoder"], atol=0, rtol=0)
        torch.testing.assert_close(model.head.state_dict(), original["head"], atol=0, rtol=0)
        torch.testing.assert_close(resumed.state_dict(), original["optimizer"], atol=0, rtol=0)
        for index, param in enumerate(model.parameters()):
            if not param.requires_grad:
                continue
            momentum = resumed.state[param]["momentum_buffer"]
            stored = snapshot["optimizer"]["state"][index]["momentum_buffer"]
            assert momentum.data_ptr() != stored.data_ptr()
            param.grad = torch.ones_like(param)
        resumed.step()
        torch.testing.assert_close(snapshot, original, atol=0, rtol=0)
