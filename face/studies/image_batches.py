"""Keep aligned RGB images on one device and transfer sampling plans per epoch."""

from collections.abc import Iterator

import numpy as np
import torch

from ..data import SIZE, PKBatchSampler, _Images


def _normalize(rgb: torch.Tensor) -> torch.Tensor:
    # Cast the contiguous NHWC slice before taking a strided view. On MPS,
    # casting an already permuted slice can lose its nonzero storage offset.
    images = rgb.float().permute(0, 3, 1, 2)
    return images.sub_(127.5).div_(127.5)


class Resident:
    """Store uint8 NHWC pixels and original identity labels without remapping."""

    def __init__(self, dataset: _Images, device: torch.device | str):
        self.labels = torch.tensor(dataset.labels, dtype=torch.long, device=device)
        self.images = torch.empty(
            (len(dataset), SIZE, SIZE, 3), dtype=torch.uint8, device=device
        )
        self.flip = dataset.flip
        cache = getattr(dataset, "cache", None)
        # Bound host staging memory even when decoding an uncached image folder.
        for start in range(0, len(dataset), 512):
            end = min(start + 512, len(dataset))
            rows = (
                cache[start:end]
                if cache is not None
                else [dataset._pixels(i) for i in range(start, end)]
            )
            pixels = np.stack(rows)
            if pixels.dtype != np.uint8 or pixels.shape != (end - start, SIZE, SIZE, 3):
                raise ValueError("Expected aligned uint8 RGB images")
            self.images[start:end].copy_(torch.from_numpy(pixels))

    def batches(
        self, sampler: PKBatchSampler, seed: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Use the sampler's current epoch and a private CPU seed for each flip draw."""
        device = self.images.device
        asynchronous = device.type == "cuda"
        indices = torch.tensor(list(sampler), dtype=torch.long, device="cpu")
        flips = None
        if self.flip:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            draws = torch.rand(indices.shape, generator=generator, device="cpu")
            flips = (draws < 0.5).to(device, non_blocking=asynchronous)
        indices = indices.to(device, non_blocking=asynchronous)
        for step in range(len(indices)):
            rows = indices[step]
            rgb = self.images.index_select(0, rows)
            if flips is not None:
                mask = flips[step, :, None, None, None]
                rgb = torch.where(mask, rgb.flip(2), rgb)
            yield _normalize(rgb), self.labels.index_select(0, rows)

    def ordered(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield all images in dataset order without augmentation, including the tail."""
        if batch_size < 1:
            raise ValueError("Expected a positive batch size")
        for start in range(0, len(self.labels), batch_size):
            rows = slice(start, start + batch_size)
            yield _normalize(self.images[rows]), self.labels[rows]
