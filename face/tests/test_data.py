from collections import Counter

import pytest
import torch
from PIL import Image

from face.data import PKBatchSampler, build_data


def test_synthetic_split_labels_and_reproducibility():
    cfg = {"kind": "synthetic", "train_ids": 3, "val_ids": 2, "test_ids": 2, "images_per_id": 4}
    data = build_data(cfg, 12, validate_test=True)
    assert set(data["train"].labels) == {0, 1, 2}
    assert set(data["val"].labels) == {3, 4}
    assert set(data["test"].labels) == {5, 6}
    train = data["train"]
    image, label = train[0]
    assert label == 0 and image.dtype == torch.float32
    assert image.shape == (3, 112, 112) and image.abs().max() <= 1
    assert torch.equal(image, build_data(cfg, 12)["train"][0][0])
    assert not torch.equal(image, train[1][0])
    assert train.fingerprint != build_data(cfg, 13)["train"].fingerprint


def _write(root, path, color, size=112):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color).save(file)


@pytest.fixture
def folder(tmp_path):
    _write(tmp_path, "train/a/sample.png", (255, 0, 128))
    _write(tmp_path, "train/b/sample.png", (0, 255, 128))
    _write(tmp_path, "val/c/sample.png", (0, 0, 255))
    return {"kind": "folder", "root": tmp_path, "flip": True}


def test_folder_preprocessing_fingerprint_and_test_isolation(folder):
    # Invalid test split must only block explicit final evaluation.
    _write(folder["root"], "test/d/sample.png", (0, 0, 255))
    data = build_data(folder, 1)
    assert set(data) == {"train", "val"}
    assert data["train"].flip and not data["val"].flip
    image, label = data["train"][0]
    assert label == 0
    torch.testing.assert_close(image[:, 0, 0], torch.tensor([1.0, -1.0, 1 / 255]))
    with pytest.raises(ValueError, match="Duplicate RGB"):
        build_data(folder, 1, validate_test=True)
    _write(folder["root"], "train/b/sample.png", (127, 255, 128))
    assert data["train"].fingerprint != build_data(folder, 1)["train"].fingerprint


def test_folder_identity_and_pixel_leakage(folder):
    _write(folder["root"], "val/A/other.png", (80, 0, 0))
    with pytest.raises(ValueError, match="Duplicate identity"):
        build_data(folder, 1)


def test_folder_cache_preserves_inputs_and_fingerprint(folder):
    reference = build_data(folder, 1)
    cached = build_data({**folder, "cache_rgb": True}, 1)
    for name, split in reference.items():
        expected = split[0]
        assert cached[name].fingerprint == split.fingerprint
        split.paths[0].unlink()
        for _ in range(2):
            torch.testing.assert_close(cached[name][0], expected)


def test_folder_detects_same_pixels_across_formats(folder):
    _write(folder["root"], "val/c/renamed.bmp", (255, 0, 128))
    with pytest.raises(ValueError, match="Duplicate RGB"):
        build_data(folder, 1)


def test_unexpected_size_requires_opt_in(folder):
    _write(folder["root"], "train/a/other.png", (18, 28, 37), size=64)
    with pytest.raises(ValueError, match="112x112"):
        build_data(folder, 1)
    data = build_data({**folder, "resize": True}, 1)
    assert data["train"][0][0].shape == (3, 112, 112)


def test_pk_exclusions_and_distributed_replay():
    labels = [i // 4 for i in range(24)] + [6, 7, 7]
    samplers = [PKBatchSampler(labels, 3, 3, 4, 23, rank, 2) for rank in range(2)]
    first, second = samplers
    assert first.excluded_count == 2 and first.excluded_samples == 3
    assert first.global_disjoint and len(first) == 4
    batches = list(first)
    assert batches == list(first)
    for left, right in zip(batches, second, strict=True):
        assert len(set(left + right)) == 18
        assert Counter(labels[i] for i in left + right) == {i: 3 for i in range(6)}
        assert len({labels[i] for i in left}) == 3
    first.set_epoch(1)
    assert batches != list(first)
    first.set_epoch(0)
    assert batches == list(first)


def test_pk_local_constraints_and_invalid_inputs():
    labels = [0, 0, 1, 1, 2]
    sampler = PKBatchSampler(labels, 2, 2, 2, 10, rank=1, world_size=2)
    assert not sampler.global_disjoint
    assert all(sorted(batch) == [0, 1, 2, 3] for batch in sampler)
    with pytest.raises(ValueError, match="Need 3 identities"):
        PKBatchSampler(labels, 3, 2, 1, 123)
    with pytest.raises(ValueError, match="K >= 2"):
        PKBatchSampler(labels, 2, 1, 1, 123)
    with pytest.raises(ValueError, match="Rank"):
        PKBatchSampler(labels, 2, 2, 1, 123, rank=1)
