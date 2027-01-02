"""Check fresh draw integrity on small synthetic PNGs and a CPU-only toy model."""

import csv
import hashlib
import io
import json
import random
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from face.studies import image_five_panel as five
from face.studies import image_reserve as reserve
from face.studies import quality_fresh as fresh


def test_original_permutation_skips_all_previous_panels():
    people = list(range(100000, 133333))
    random.Random(2030).shuffle(people)
    assert fresh._subjects() == {
        "val": sorted(people[8000:10000]),
        "test": sorted(people[10000:12000]),
    }
    confirm = fresh._subjects("confirm")
    assert confirm == {
        "val": sorted(people[12000:14000]),
        "test": sorted(people[14000:16000]),
    }
    mirror = fresh._subjects("mirror")
    assert mirror == {
        "val": sorted(people[16000:18000]),
        "test": sorted(people[18000:20000]),
    }
    margin = fresh._subjects("margin")
    assert margin == {
        "val": sorted(people[20000:22000]),
        "test": sorted(people[22000:24000]),
    }
    groups = (
        five._subjects(),
        reserve._subjects(),
        fresh._subjects(),
        confirm,
        mirror,
        margin,
    )
    assert len({i for g in groups for split in g.values() for i in split}) == 24000


def _pixels(owner, slot):
    image = Image.new("RGB", (112, 112), (owner, slot, 90))
    # The toy encoder reads the top left pixel. Only a width flip moves this marker there.
    image.putpixel((111, 0), (owner + 24, slot, 90))
    return image


def _png(owner, slot):
    buffer = io.BytesIO()
    _pixels(owner, slot).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(five, "SUBJECTS", range(100000, 100024))
    monkeypatch.setattr(five, "PER_SPLIT", 2)
    monkeypatch.setattr(reserve, "PER_SPLIT", 2)
    archive = tmp_path / five.ARCHIVE
    with zipfile.ZipFile(archive, "w") as source:
        for i, owner in enumerate(five.SUBJECTS):
            for slot in range(5):
                source.writestr(f"{owner}/{slot}.png", _png(i, slot))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(five, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(reserve, "ARCHIVE_SHA256", digest)
    pilot, primary, old, prior, out = (
        tmp_path / name for name in ("pilot", "main", "five", "reserve", "fresh")
    )

    def inventory(p, main):
        assert (p, main) == (pilot, primary)
        return {"1", "2"}, {
            hashlib.sha256(_pixels(i, 0).tobytes()).digest() for i in (80, 81)
        }

    monkeypatch.setattr(five, "_inventory", inventory)
    five.prepare(archive, pilot, primary, old, digest)
    reserve.prepare(archive, pilot, primary, old, prior)
    return archive, pilot, primary, old, prior, out


@pytest.mark.parametrize("origin", ["pilot", "main", "five", "reserve", "val", "test"])
def test_duplicate_pixels_block_publication(sample, monkeypatch, origin):
    extract = five._extract

    def duplicate(source, folder, subjects):
        extract(source, folder, subjects)
        if folder.name == "test":
            previous = {
                "pilot": 80,
                "main": 81,
                "five": five._subjects()["val"][0] - 100000,
                "reserve": reserve._subjects()["test"][0] - 100000,
                "val": fresh._subjects()["val"][0] - 100000,
                "test": subjects[0] - 100000,
            }
            image = folder / str(subjects[-1]) / "4.png"
            image.write_bytes(_png(previous[origin], 0))

    monkeypatch.setattr(five, "_extract", duplicate)
    with pytest.raises(ValueError, match="Duplicate RGB"):
        fresh.prepare(*sample)
    assert not sample[-1].exists() and not list(sample[-1].parent.glob("fresh-*"))


@pytest.mark.parametrize("origin", ["five", "reserve", "val"])
def test_duplicate_subjects_across_draws(sample, monkeypatch, origin):
    groups = fresh._subjects()
    previous = {"five": five._subjects(), "reserve": reserve._subjects(), "val": groups}
    groups["test"] = previous[origin]["val"]
    monkeypatch.setattr(fresh, "_subjects", lambda draw: groups)
    with pytest.raises(ValueError, match="Duplicate identity"):
        fresh.prepare(*sample)
    assert not sample[-1].exists()


@pytest.mark.parametrize("fault", ["identity", "pixels", "fingerprint", "wrong_draw"])
@pytest.mark.parametrize(
    "draw,earlier",
    [
        ("confirm", "fresh"),
        ("mirror", "fresh"),
        ("mirror", "confirm"),
        ("margin", "fresh"),
        ("margin", "confirm"),
        ("margin", "mirror"),
    ],
)
def test_draw_verifies_and_excludes_previous(
    sample, monkeypatch, tmp_path, fault, draw, earlier
):
    fresh.prepare(*sample)
    prior = {"previous_fresh": sample[-1]}
    if draw in ("mirror", "margin"):
        fresh.prepare(*sample[:-1], tmp_path / "confirm", **prior)
        prior["previous_confirm"] = tmp_path / "confirm"
    if draw == "margin":
        fresh.prepare(*sample[:-1], tmp_path / "mirror", **prior)
        prior["previous_mirror"] = tmp_path / "mirror"
    key = f"previous_{earlier}"
    previous = prior[key]
    out = tmp_path / draw
    subjects = fresh._subjects
    if fault == "identity":

        def overlap(name):
            groups = subjects(name)
            if name == draw:
                groups["val"] = subjects(earlier)["test"]
            return groups

        monkeypatch.setattr(fresh, "_subjects", overlap)
    elif fault == "pixels":
        extract = five._extract
        original = next((previous / "val").glob("*/0.png")).read_bytes()

        def duplicate(source, folder, group):
            extract(source, folder, group)
            if folder.name == "test":
                (folder / str(group[0]) / "0.png").write_bytes(original)

        monkeypatch.setattr(five, "_extract", duplicate)
    elif fault == "fingerprint":
        next((previous / "val").glob("*/0.png")).write_bytes(_png(99, 0))
    else:
        prior[key] = sample[-2]
    with pytest.raises(
        ValueError, match="Duplicate identity|Duplicate RGB|fingerprint|manifest"
    ):
        fresh.prepare(*sample[:-1], out, **prior)
    assert not out.exists() and not list(tmp_path.glob(f"{draw}-*"))


def test_mirror_requires_all_preceding_draws(sample, tmp_path):
    with pytest.raises(ValueError, match="requires --previous-fresh"):
        fresh.prepare(*sample, previous_confirm=tmp_path / "confirm")


@pytest.mark.parametrize("missing", ["fresh", "confirm", "both"])
def test_margin_requires_all_preceding_draws(sample, tmp_path, missing):
    with pytest.raises(ValueError, match="requires --previous-fresh"):
        fresh.prepare(
            *sample,
            previous_fresh=tmp_path / "fresh" if missing == "confirm" else None,
            previous_confirm=tmp_path / "confirm" if missing == "fresh" else None,
            previous_mirror=tmp_path / "mirror",
        )


@pytest.mark.parametrize("fault", ["name", "size", "sha", "crc", "five", "reserve"])
def test_archive_and_previous_panels_are_checked(sample, monkeypatch, fault):
    archive, pilot, primary, old, prior, out = sample
    if fault == "name":
        archive = archive.rename(archive.with_name("other.zip"))
    elif fault == "size":
        monkeypatch.setattr(five, "ARCHIVE_SIZE", 1)
    elif fault == "sha":
        monkeypatch.setattr(reserve, "ARCHIVE_SHA256", "0" * 64)
    elif fault == "crc":
        image = _png(0, 0)
        archive.write_bytes(archive.read_bytes().replace(image, b"!" + image[1:]))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        monkeypatch.setattr(reserve, "ARCHIVE_SHA256", digest)
    else:
        panel = old if fault == "five" else prior
        next((panel / "test").glob("*/0.png")).write_bytes(_png(99, 0))
    with pytest.raises(ValueError, match="name or size|SHA-256|CRC|fingerprint"):
        fresh.prepare(archive, pilot, primary, old, prior, out)
    assert not out.exists()


class _Toy(torch.nn.Module):
    def forward(self, images):
        assert not self.training and images.device.type == "cpu"
        rgb = (127.5 * images[:, :, 0, 0] + 127.5).round().long()
        code = 5 * rgb[:, 0] + rgb[:, 1]
        return torch.nn.functional.one_hot(code, 512).float()


def _toy_encoder(folder, seed, arm):
    assert folder.name == f"seed-{seed}" and arm == "A0"
    path = folder / arm / "final.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(bytes([seed]))
    return _Toy()


@pytest.mark.parametrize("draw", ["fresh", "confirm", "mirror", "margin"])
def test_fresh_manifest_and_cpu_replay(sample, monkeypatch, tmp_path, draw):
    manifest = fresh.prepare(*sample)
    source = sample[-1]
    if draw in ("confirm", "mirror", "margin"):
        source = tmp_path / "confirm"
        manifest = fresh.prepare(*sample[:-1], source, previous_fresh=sample[-1])
        assert manifest["subject_slices"] == {"val": [12, 14], "test": [14, 16]}
        assert manifest["fresh_identities_checked"] == 4
        assert manifest["fresh_images_checked"] == 20
    else:
        assert manifest["subject_slices"] == {"val": [8, 10], "test": [10, 12]}
        assert "fresh_images_checked" not in manifest
    if draw in ("mirror", "margin"):
        source = tmp_path / "mirror"
        manifest = fresh.prepare(
            *sample[:-1],
            source,
            previous_fresh=sample[-1],
            previous_confirm=tmp_path / "confirm",
        )
        assert manifest["subject_slices"] == {"val": [16, 18], "test": [18, 20]}
        for earlier in ("fresh", "confirm"):
            assert manifest[f"{earlier}_identities_checked"] == 4
            assert manifest[f"{earlier}_images_checked"] == 20
    if draw == "margin":
        source = tmp_path / "margin"
        manifest = fresh.prepare(
            *sample[:-1],
            source,
            previous_fresh=sample[-1],
            previous_confirm=tmp_path / "confirm",
            previous_mirror=tmp_path / "mirror",
        )
        assert manifest["subject_slices"] == {"val": [20, 22], "test": [22, 24]}
        for earlier in ("fresh", "confirm", "mirror"):
            assert manifest[f"{earlier}_identities_checked"] == 4
            assert manifest[f"{earlier}_images_checked"] == 20
    assert manifest == json.loads((source / "manifest.json").read_text())
    assert manifest["identity_overlap"] == manifest["decoded_rgb_overlap"] == 0
    assert manifest["reserve_images_checked"] == 20
    with pytest.raises(FileExistsError):
        fresh.prepare(*sample)
    monkeypatch.setattr(fresh.image_fit_data, "_encoder", _toy_encoder)
    out = tmp_path / "encoded"
    fresh.encode(tmp_path, source, out, torch.device("cpu"))
    with (out / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["seed"]) for row in rows] == [42, 43, 44, 45]
    for row in rows:
        seed = int(row["seed"])
        assert row["images"] == "20"
        assert row["checked"] == ("32" if draw == "mirror" else "16")
        assert row["checkpoint"] == hashlib.sha256(bytes([seed])).hexdigest()
        for key in ("max_abs", "max_l2", "max_cosine_abs"):
            assert float(row[key]) == 0
        variants = [("vectors", "", 0)]
        if draw == "mirror":
            variants.append(("flipped", "-flip", 24))
        else:
            assert "flipped" not in row
            assert not (out / f"seed-{seed}-flip.npz").exists()
        for key, suffix, shift in variants:
            path = out / f"seed-{seed}{suffix}.npz"
            assert row[key] == hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as result:
                assert sorted(result.files) == ["test", "val"]
                for name, subjects in fresh._subjects(draw).items():
                    z = result[name]
                    assert z.dtype == np.float32 and z.shape == (2, 5, 512)
                    owners = np.array(subjects)[:, None] - 100000 + shift
                    expected = owners * 5 + np.arange(5)
                    np.testing.assert_array_equal(z, np.eye(512)[expected])
    with pytest.raises(FileExistsError):
        fresh.encode(tmp_path, source, out, torch.device("cpu"))
    next((source / "val").glob("*/0.png")).write_bytes(_png(99, 0))
    with pytest.raises(ValueError, match="fingerprint"):
        fresh._inputs(source)


def test_fourth_draw_encode_rejects_missing_third_panel_checks(sample, tmp_path):
    fresh.prepare(*sample)
    source = tmp_path / "confirm"
    manifest = fresh.prepare(*sample[:-1], source, previous_fresh=sample[-1])
    del manifest["fresh_images_checked"]
    (source / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        fresh._inputs(source)


@pytest.mark.parametrize("flipped_only", [False, True])
def test_bad_cpu_replay_never_publishes_vectors(
    sample, monkeypatch, tmp_path, flipped_only
):
    fresh.prepare(*sample)
    source = sample[-1]
    if flipped_only:
        confirm = tmp_path / "confirm"
        fresh.prepare(*sample[:-1], confirm, previous_fresh=source)
        source = tmp_path / "mirror"
        fresh.prepare(
            *sample[:-1], source, previous_fresh=sample[-1], previous_confirm=confirm
        )
    monkeypatch.setattr(fresh.image_fit_data, "_encoder", _toy_encoder)
    encode = fresh.metric_encode._encode

    def swapped(model, pixels, device):
        z = encode(model, pixels, device)
        if flipped_only and pixels[0, 0, 0, 0, 0] < 24:
            return z
        return z[::-1].copy()

    monkeypatch.setattr(fresh.metric_encode, "_encode", swapped)
    out = tmp_path / "encoded"
    with pytest.raises(ValueError, match="tolerance|replay"):
        fresh.encode(tmp_path, source, out, torch.device("cpu"))
    assert not out.exists() and not list(tmp_path.glob("encoded-*"))
