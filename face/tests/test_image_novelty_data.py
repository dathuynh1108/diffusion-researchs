"""Use synthetic RGB codes for both the owner and the source image index."""

import hashlib
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from face.studies import image_novelty_data as novelty

TRAIN = [1, 2, 10, 11]
VAL = [3, 4, 12, 13]
USED = [0, 1, 3, 7, 9, 10, 11, 16]


def png(owner, slot, *, compression=6):
    stream = io.BytesIO()
    Image.new("RGB", (112, 112), (owner, slot, 95)).save(
        stream, "PNG", compress_level=compression
    )
    return stream.getvalue()


def write_archive(archive, monkeypatch, overrides=None):
    with zipfile.ZipFile(archive, "w") as z:
        for owner in TRAIN:
            for i in range(72):
                payload = (overrides or {}).get((owner, i)) or png(owner, i)
                z.writestr(f"{owner}/{i}.png", payload)
    monkeypatch.setattr(novelty, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(
        novelty, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()
    )


@pytest.fixture
def sample(tmp_path, monkeypatch):
    archive, pilot = tmp_path / "toy.zip", tmp_path / "pilot"
    monkeypatch.setattr(novelty, "OWNERS", 3)
    monkeypatch.setattr(novelty, "SPLITS", {"train": (4, 32), "val": (4, 10)})
    train = [18 * b + i for b in range(4) for i in USED]
    val = [0, 10, 15, 18, 28, 33, 37, 49, 55, 67]
    pixels, ids = set(), set()
    for name, owners, slots in (
        ("train", TRAIN, train),
        ("val", VAL, val),
        ("test", [7], [9]),
    ):
        for owner in owners:
            folder = pilot / name / str(owner)
            folder.mkdir(parents=True)
            ids.add(str(owner))
            for slot in slots:
                (folder / f"{slot}.png").write_bytes(png(owner, slot))
                pixels.add(hashlib.sha256(bytes((owner, slot, 95)) * 112**2).digest())

    def inventory(path):
        assert path == pilot
        return ids.copy(), pixels.copy()

    monkeypatch.setattr(novelty, "pilot_inventory", inventory)
    write_archive(archive, monkeypatch)
    return archive, pilot


def test_matched_blocks_and_seed(sample, capsys):
    arrays = novelty.build(*sample)
    assert capsys.readouterr().out == "photo_duplicates_skipped=0\n"
    assert list(arrays) == ["seen", "photo", "identity"]
    for key, x in arrays.items():
        assert x.shape == (3, 8, 112, 112, 3) and x.dtype == np.uint8
        owners = [3, 4, 13] if key == "identity" else [10, 11, 2]
        np.testing.assert_array_equal(
            x[:, :, 0, 0, 0], np.repeat(owners, 8).reshape(3, 8)
        )
        slots = x[:, :, 0, 0, 1]
        np.testing.assert_array_equal(slots // 18, np.repeat([range(4)] * 3, 2, axis=1))
        if key != "identity":
            assert np.all(np.isin(slots % 18, USED) == (key == "seen"))
    np.testing.assert_array_equal(
        arrays["seen"][0, :, 0, 0, 1], [0, 16, 21, 28, 36, 37, 61, 55]
    )
    np.testing.assert_array_equal(
        arrays["photo"][0, :, 0, 0, 1], [17, 6, 20, 35, 48, 40, 62, 71]
    )
    np.testing.assert_array_equal(
        arrays["identity"][0, :, 0, 0, 1], [10, 0, 18, 28, 37, 49, 55, 67]
    )


def test_unused_rgb_duplicates_resample_inside_block(sample, monkeypatch, capsys):
    # Matching RGB, differently compressed. Includes a test image, an unselected
    # training owner, an unselected val owner, and a previously drawn new photo.
    write_archive(
        sample[0],
        monkeypatch,
        {
            (10, 17): png(7, 9, compression=0),
            (10, 6): png(1, 0, compression=0),
            (10, 13): png(12, 15, compression=0),
            (11, 15): png(10, 8, compression=0),
        },
    )
    photo = novelty.build(*sample)["photo"]
    np.testing.assert_array_equal(photo[:2, :2, 0, 0, 1], [[8, 5], [14, 8]])
    assert capsys.readouterr().out == "photo_duplicates_skipped=4\n"


def test_unused_block_exhaustion_is_fatal(sample, monkeypatch):
    write_archive(
        sample[0], monkeypatch, {(10, i): png(7, 9) for i in range(18) if i not in USED}
    )
    with pytest.raises(ValueError, match="two distinct"):
        novelty.build(*sample)


def test_check_digest_before_pilot(sample, monkeypatch):
    monkeypatch.setattr(novelty, "ARCHIVE_SHA256", "0" * 64)
    monkeypatch.setattr(
        novelty, "pilot_inventory", lambda _: pytest.fail("opened pilot")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        novelty.build(*sample)


def test_reject_failed_pilot_fingerprint(sample, monkeypatch):
    def invalid(path):
        raise ValueError("Pilot fingerprint mismatch")

    monkeypatch.setattr(novelty, "pilot_inventory", invalid)
    with pytest.raises(ValueError, match="fingerprint"):
        novelty.build(*sample)


def test_next_block_disjoint_from_first(sample, monkeypatch):
    monkeypatch.setattr(novelty, "OWNERS", 2)
    original = novelty.build(*sample)
    second = novelty.build(*sample, train_offset=2)
    a = original["seen"][:, 0, 0, 0, 0]
    b = second["photo"][:, 0, 0, 0, 0]
    assert set(a).isdisjoint(b)
    assert set(a) | set(b) == set(TRAIN)
    np.testing.assert_array_equal(second["seen"][:, 0, 0, 0, 0], b)
    with pytest.raises(ValueError, match="owner block"):
        novelty.build(*sample, train_offset=3)
