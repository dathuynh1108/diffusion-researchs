"""Guards for the separated endpoint, support and external-gallery inputs."""

import hashlib

import numpy as np
import pytest
import torch

from face.studies import connectivity_data as data


def test_fresh_endpoint_and_support_selection():
    order = data.indices(6000, range(72), 3)
    assert order == data.indices(6000, reversed(range(72)), 3)
    assert order != data.indices(6001, range(72), 3)
    assert len(order) == len(set(order)) == 20
    assert [n // 18 for n in order[:12]] == [i for i in range(4) for _ in range(3)]
    assert [n // 18 for n in order[12:]] == [i for i in range(4) for _ in range(2)]


def test_external_selection_uses_available_files_only():
    available = [0, 4, 9, 20, 22, 31, 42, 47, 58, 70]
    chosen = data.indices(4000, available, 0)
    assert set(chosen) <= set(available)
    assert len(set(chosen)) == 8
    assert [n // 18 for n in chosen] == [i for i in range(4) for _ in range(2)]
    with pytest.raises(ValueError, match="Incomplete"):
        data.indices(4000, available[:-1], 0)
    with pytest.raises(ValueError, match="Repeated"):
        data.indices(4000, available + [9], 0)
    with pytest.raises(ValueError, match="Invalid"):
        data.indices(4000, available + [72], 0)


def test_panel_rejects_past_and_current_pixel_duplicates():
    panel = data._Panel()
    a = np.zeros((112, 112, 3), dtype=np.uint8)
    b = np.ones_like(a)
    seen = {hashlib.sha256(a).digest()}
    with pytest.raises(ValueError, match="Duplicate decoded"):
        panel.add(6000, 1, a, seen=seen)
    panel.add(6000, 2, b, seen=seen)
    with pytest.raises(ValueError, match="Duplicate decoded"):
        panel.add(6001, 3, b.copy(), seen=seen)
    assert panel.labels == [6000]


def test_encode_honors_source_order_rgb_and_unit_norm():
    class FirstPixel(torch.nn.Module):
        def forward(self, x):
            z = x.new_zeros((len(x), 512))
            z[:, 0] = x[:, 0, 0, 0]
            return z

    panel = data._Panel()
    for subject, value in ((6000, 0), (6001, 255)):
        panel.add(subject, 0, np.full((112, 112, 3), value, dtype=np.uint8))
    z, meta = data._encode(FirstPixel(), panel, [6000, 6001], 1, "cpu", 1)
    assert z.shape == (2, 1, 512)
    assert z[:, 0, 0].tolist() == [-1, 1]
    assert meta["sha256"] == hashlib.sha256(z).hexdigest()
    with pytest.raises(ValueError, match="order"):
        data._encode(FirstPixel(), panel, [6001, 6000], 1, "cpu", 1)
    panel.rgb[0].fill(127)
    with pytest.raises(ValueError, match="Non-unit"):
        data._encode(FirstPixel(), panel, [6000, 6001], 1, "cpu", 1)


def test_refuse_wrong_checkpoint_or_existing_output(tmp_path):
    checkpoint = tmp_path / "A0" / "seed-43" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"other snapshot")
    with pytest.raises(ValueError, match="fixed A0"):
        data.prepare(tmp_path, tmp_path, tmp_path, "cpu")
    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        data.prepare(tmp_path, tmp_path, tmp_path, "cpu")
