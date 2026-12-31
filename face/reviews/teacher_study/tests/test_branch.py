"""Exercise the epoch 6 checkpoint using synthetic CPU inputs only."""

import numpy as np
import torch
from face.reviews.teacher_study.analysis import adapter
from face.reviews.teacher_study.analysis.cfp import unit


def test_switch_matches_uninterrupted_schedule():
    rng = np.random.default_rng(292)
    z = unit(rng.normal(size=(100, 1, 512)) + rng.normal(size=(100, 14, 512)))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            runs = {a: (w, h) for a, w, h in adapter.train(z, 42, "cpu")}
            model = adapter.build(42, "cpu")
            opt = adapter.optimizer(model)
            x = torch.tensor(z, dtype=torch.float32)
            groups = adapter.batches(42, "cpu")
            expected = []
            # No cloning, branch labels or optimizer resets in the reference.
            for start, end, arm in [(1, 2, "A0"), (3, 6, "A5v2"), (7, 12, "A3")]:
                expected.extend(
                    adapter.train_block(model, opt, x, groups, start, end, arm)
                )
    finally:
        torch.set_num_threads(threads)

    w, history = runs["switch"]
    assert history[:6] == runs["A5v2"][1][:6]
    assert len(history) == 12 and history == expected
    np.testing.assert_array_equal(w, model["map"].weight.detach().numpy())
    assert not np.array_equal(w, runs["A5v2"][0])
