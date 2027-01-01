"""Exercise resident training batches using synthetic pixel arrays only."""

import numpy as np
import pytest
import torch

from face.data import SIZE, PKBatchSampler, _Images
from face.studies.image_batches import Resident

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")


class _Toy(_Images):
    def __init__(self, cached, flip):
        super().__init__(flip)
        self.labels = [7, 7, 7, 21, 21, 21, 50, 50, 50]
        rng = np.random.default_rng(17)
        self.rgb = rng.integers(0, 256, (len(self), SIZE, SIZE, 3), dtype=np.uint8)
        self.cache = list(self.rgb) if cached else None
        self.reads = 0

    def _pixels(self, index):
        self.reads += 1
        return self.rgb[index]


def _collect(batches):
    images, labels = [], []
    for x, y in batches:
        assert x.shape == (len(y), 3, SIZE, SIZE)
        assert x.dtype == torch.float32
        assert x.is_contiguous(memory_format=torch.channels_last)
        assert y.dtype == torch.long
        images.append(x.cpu())
        labels.append(y.cpu())
    return torch.cat(images), torch.cat(labels), [len(y) for y in labels]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_ordered_matches_dataset_without_flipping(cached, device):
    data = _Toy(cached, flip=True)
    panel = Resident(data, device)
    assert panel.images.device.type == panel.labels.device.type == device
    assert panel.images.shape == data.rgb.shape and panel.images.dtype == torch.uint8
    assert data.reads == (0 if cached else len(data))
    images, labels, sizes = _collect(panel.ordered(4))
    assert sizes == [4, 4, 1]
    assert labels.tolist() == data.labels
    reference = _Toy(False, flip=False)
    expected = torch.stack([reference[i][0] for i in range(len(data))])
    torch.testing.assert_close(images, expected, atol=1.2e-7, rtol=0)
    assert torch.equal(panel.images.cpu(), torch.from_numpy(data.rgb))
    with pytest.raises(ValueError, match="positive"):
        list(panel.ordered(0))


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_training_respects_sampler_and_draws_fresh_flips_per_occurrence(flip, device):
    data = _Toy(False, flip)
    panel = Resident(data, torch.device(device))
    sampler = PKBatchSampler(data.labels, p=2, k=2, batches_per_epoch=5, seed=13)
    reference = _Toy(False, flip)
    original_state = torch.random.get_rng_state()
    for epoch, seed in [(0, 31), (1, 32), (0, 31)]:
        sampler.set_epoch(epoch)
        images, labels, sizes = _collect(panel.batches(sampler, seed))
        assert sizes == [4] * 5
        assert torch.equal(torch.random.get_rng_state(), original_state)
        # The regular dataset draws one CPU uniform variate per sampled image.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            expected = [reference[i] for batch in sampler for i in batch]
        torch.testing.assert_close(
            images, torch.stack([x for x, _ in expected]), atol=1.2e-7, rtol=0
        )
        assert labels.tolist() == [label for _, label in expected]
    assert data.reads == len(data)
    assert torch.equal(panel.images.cpu(), torch.from_numpy(data.rgb))
