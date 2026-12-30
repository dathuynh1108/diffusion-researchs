"""Aligned RGB datasets and deterministic per-rank identity batches."""

from __future__ import annotations

import hashlib
import random
import unicodedata
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

SIZE = 112
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _read_rgb(path: Path, resize: bool) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE) and not resize:
            raise ValueError(f"Expected prealigned {SIZE}x{SIZE} images, got {image.size}")
        rgb = image.convert("RGB")
        if rgb.size != (SIZE, SIZE):
            rgb = rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return np.array(rgb, dtype=np.uint8)


class _Images(Dataset):
    def __init__(self, flip: bool):
        self.flip = flip
        self.labels: list[int] = []
        self.fingerprint: str

    def __len__(self) -> int:
        return len(self.labels)

    def _pixels(self, index: int) -> np.ndarray:
        raise NotImplementedError

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rgb = torch.from_numpy(self._pixels(index)).permute(2, 0, 1)
        if self.flip and torch.rand(()) < 0.5:
            rgb = rgb.flip(-1)
        return rgb.contiguous().float().sub_(127.5).div_(127.5), self.labels[index]


class _Synthetic(_Images):
    """A low-resolution pattern per identity plus independent per-image noise."""

    def __init__(self, split: int, first_id: int, count: int, views: int, seed: int, flip: bool):
        super().__init__(flip)
        if min(count, views) < 1 or seed < 0:
            raise ValueError("Synthetic data needs positive counts and a nonnegative seed")
        self.seed, self.split = seed, split
        self.labels = [label for label in range(first_id, first_id + count) for _ in range(views)]
        source = f"patterns-v1:{split}:{first_id}:{count}:{views}:{seed}:{flip}"
        self.fingerprint = hashlib.sha256(source.encode()).hexdigest()

    def _pixels(self, index: int) -> np.ndarray:
        pattern = np.random.default_rng([self.seed, self.split, self.labels[index], 0])
        noise = np.random.default_rng([self.seed, self.split, index, 1])
        base = pattern.integers(32, 224, size=(14, 14, 3), dtype=np.int16)
        pixels = base.repeat(8, axis=0).repeat(8, axis=1)
        pixels += noise.integers(-16, 17, size=pixels.shape, dtype=np.int16)
        return pixels.astype(np.uint8)


class _Folder(_Images):
    def __init__(
        self,
        directory: Path,
        first_id: int,
        flip: bool,
        resize: bool,
        seen_ids: set[str],
        seen_images: set[bytes],
        cache_rgb: bool = False,
    ):
        super().__init__(flip)
        self.resize = resize
        self.paths: list[Path] = []
        self.cache: list[np.ndarray] | None = [] if cache_rgb else None
        digest = hashlib.sha256(f"aligned-v1:{first_id}:{flip}:{resize}".encode())
        identities = sorted(
            p for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        if not identities:
            raise ValueError(f"No identity directories in {directory.name}")
        for label, identity in enumerate(identities, start=first_id):
            key = unicodedata.normalize("NFC", identity.name).casefold()
            if key in seen_ids:
                raise ValueError(f"Duplicate identity name in or across splits at {directory.name}")
            seen_ids.add(key)
            files = sorted(
                path
                for path in identity.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_TYPES
            )
            if not files:
                raise ValueError(f"Identity without supported images in {directory.name}")
            for path in files:
                # Hash the actual model input before random augmentation, not the
                # container bytes. Metadata or a changed filename cannot hide a duplicate.
                pixels = _read_rgb(path, resize)
                content = hashlib.sha256(pixels.tobytes()).digest()
                if content in seen_images:
                    raise ValueError(f"Duplicate RGB image in or across splits at {directory.name}")
                seen_images.add(content)
                digest.update(path.relative_to(directory).as_posix().encode() + b"\0" + content)
                self.paths.append(path)
                self.labels.append(label)
                if self.cache is not None:
                    self.cache.append(pixels)
        self.fingerprint = digest.hexdigest()

    def _pixels(self, index: int) -> np.ndarray:
        if self.cache is not None:
            return self.cache[index]
        return _read_rgb(self.paths[index], self.resize)


def build_data(cfg: dict, seed: int, *, validate_test: bool = False) -> dict[str, _Images]:
    """Open only the requested splits. The training path never scans the test split."""
    result = {}
    seen_ids: set[str] = set()
    seen_images: set[bytes] = set()
    first_id = 0
    splits = ("train", "val", "test") if validate_test else ("train", "val")
    for number, name in enumerate(splits):
        flip = name == "train" and cfg.get("flip", False)
        if cfg["kind"] == "synthetic":
            split = _Synthetic(
                number,
                first_id,
                cfg.get(f"{name}_ids", 16 if name == "train" else 4),
                cfg.get("images_per_id", 8),
                seed,
                flip,
            )
        elif cfg["kind"] == "folder":
            split = _Folder(
                Path(cfg["root"]).expanduser() / name,
                first_id,
                flip,
                cfg.get("resize", False),
                seen_ids,
                seen_images,
                cache_rgb=cfg.get("cache_rgb", False),
            )
        else:
            raise ValueError("data.kind must be 'synthetic' or 'folder'")
        result[name] = split
        first_id = split.labels[-1] + 1
    return result


class PKBatchSampler(Sampler[list[int]]):
    """Each local batch draws P identities and K distinct images per identity.

    Identities with fewer than K images are counted and skipped. Sampling across
    batches is with replacement. If global disjointness is infeasible, ranks draw
    identities independently while preserving the local P×K requirement.
    """

    def __init__(
        self,
        labels: Sequence[int],
        p: int,
        k: int,
        batches_per_epoch: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        if p < 2 or k < 2 or batches_per_epoch < 1:
            raise ValueError("Require P >= 2, K >= 2 and a positive number of batches")
        if not 0 <= rank < world_size:
            raise ValueError("Rank must be in [0, world_size)")
        by_id = defaultdict(list)
        for index, label in enumerate(labels):
            by_id[int(label)].append(index)
        self.groups = [group for group in by_id.values() if len(group) >= k]
        self.excluded_count = len(by_id) - len(self.groups)
        self.excluded_samples = len(labels) - sum(map(len, self.groups))
        if len(self.groups) < p:
            raise ValueError(
                f"Need {p} identities with at least {k} images; found {len(self.groups)}"
            )
        self.global_disjoint = len(self.groups) >= p * world_size
        self.rank, self.world_size = rank, world_size
        self.p, self.k = p, k
        self.batches, self.seed, self.epoch = batches_per_epoch, seed, 0

    def __len__(self) -> int:
        return self.batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        seed = f"{self.seed}:{self.epoch}"
        identity_rng = random.Random(f"{seed}:ids:{0 if self.global_disjoint else self.rank}")
        image_rng = random.Random(f"{seed}:images:{self.rank}")
        count = self.p * self.world_size if self.global_disjoint else self.p
        start = self.p * self.rank if self.global_disjoint else 0
        for _ in range(self.batches):
            groups = identity_rng.sample(self.groups, count)[start : start + self.p]
            yield [index for group in groups for index in image_rng.sample(group, self.k)]
