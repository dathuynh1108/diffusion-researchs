"""Synthetic owner and source-slot codes for the held-out training views."""

import hashlib
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from face.data import _Folder
from face.studies import image_fit_data
from face.studies import metric_views as views

OWNERS = (1, 2, 10)
USED = {18 * b + i for b in range(4) for i in (0, 1, 3, 7, 9, 10, 11, 16)}


def _png(owner, slot, *, flip=False, level=1):
    image = Image.new("RGB", (112, 112), (owner, slot, 99))
    image.putpixel((0, 0), (owner, slot, 7))
    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    stream = io.BytesIO()
    image.save(stream, "PNG", compress_level=level)
    return stream.getvalue()


def _sample(tmp_path, monkeypatch, overrides=None):
    archive, pilot = tmp_path / "toy.zip", tmp_path / "pilot"
    with zipfile.ZipFile(archive, "w") as source:
        for owner in OWNERS:
            folder = pilot / "train" / str(owner)
            folder.mkdir(parents=True)
            for slot in range(72):
                raw = (overrides or {}).get((owner, slot), _png(owner, slot))
                source.writestr(f"{owner}/{slot}.png", raw)
                if slot in USED:
                    (folder / f"{slot}.png").write_bytes(raw)
    ids, pixels = set(), set()
    train = _Folder(pilot / "train", 0, True, False, ids, pixels)
    # Simulate one additional pilot validation or test image.
    pixels.add(hashlib.sha256(bytes((9, 8, 7)) * 112**2).digest())
    monkeypatch.setattr(views, "OWNERS", len(OWNERS))
    monkeypatch.setattr(image_fit_data, "OWNERS", len(OWNERS))
    monkeypatch.setattr(views, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(
        views, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(views, "pilot_inventory", lambda _: (ids.copy(), pixels.copy()))
    return archive, pilot, train


def test_matches_fit_order_and_reserves_previous_draw(tmp_path, monkeypatch):
    archive, pilot, train = _sample(tmp_path, monkeypatch)
    x = views.build(archive, pilot)
    assert x.shape == (3, 8, 112, 112, 3) and x.dtype == np.uint8
    rows = image_fit_data._rows(train)
    expected_owners = [int(train.paths[row[0]].parent.name) for row in rows]
    assert expected_owners == [1, 10, 2]
    np.testing.assert_array_equal(
        x[:, :, 0, 0, 0], np.repeat(expected_owners, 8).reshape(3, 8)
    )
    slots = x[:, :, 0, 0, 1]
    np.testing.assert_array_equal(
        slots,
        [
            [2, 22, 40, 58, 6, 33, 42, 68],
            [8, 30, 42, 58, 13, 32, 50, 66],
            [4, 30, 49, 59, 8, 33, 51, 67],
        ],
    )
    assert np.all(x[:, :, 0, 0, 2] == 7)
    assert not USED.intersection(slots.ravel())
    with zipfile.ZipFile(archive) as source:
        for i, owner in enumerate(expected_owners):
            earlier = np.empty_like(x[i])
            directory = pilot / "train" / str(owner)
            assert views.novelty._draw(source, directory, "photo", set(), earlier) == 0
            assert set(earlier[:, 0, 0, 1]).isdisjoint(slots[i])


@pytest.mark.parametrize(
    "other",
    [
        _png(1, 0, level=9),  # another owner's training image, different PNG bytes
        _png(1, 0, flip=True),
        _png(1, 2),  # selected unused image from an earlier owner
        _png(1, 2, flip=True),
        _png(2, 13),  # first slot of the earlier photo probe
        _png(2, 17, flip=True),  # unused candidate outside both draws
    ],
)
def test_duplicate_or_flipped_pixels_are_never_replaced(tmp_path, monkeypatch, other):
    archive, pilot, _ = _sample(tmp_path, monkeypatch, {(2, 4): other})
    with pytest.raises(ValueError, match="Duplicate"):
        views.build(archive, pilot)


def test_checks_all_pilot_splits(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (112, 112), (9, 8, 7)).save(buffer, "PNG")
    archive, pilot, _ = _sample(tmp_path, monkeypatch, {(2, 4): buffer.getvalue()})
    with pytest.raises(ValueError, match="Duplicate"):
        views.build(archive, pilot)


@pytest.mark.parametrize("issue", ["sha", "owner", "block", "missing"])
def test_reject_unverified_source_or_unbalanced_fit(tmp_path, monkeypatch, issue):
    archive, pilot, _ = _sample(tmp_path, monkeypatch)
    folder = pilot / "train/1"
    if issue == "sha":
        monkeypatch.setattr(views, "ARCHIVE_SHA256", "0" * 64)
        monkeypatch.setattr(
            views, "pilot_inventory", lambda _: pytest.fail("opened pilot")
        )
    elif issue == "owner":
        folder.rename(pilot / "train/3")
    elif issue == "block":
        (folder / "0.png").rename(folder / "20.png")
    else:
        (folder / "0.png").unlink()
    with pytest.raises(ValueError, match="SHA-256|identities|per block|32 distinct"):
        views.build(archive, pilot)
