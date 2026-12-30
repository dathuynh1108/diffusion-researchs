import hashlib
import io
import json
import random
import zipfile

import pytest
from PIL import Image

from face import prepare_digiface as pilot


def test_small_pilot_matches_manifest_and_rejects_corrupt_source(tmp_path, monkeypatch):
    # A tiny synthetic archive keeps the source image-index convention.
    source = tmp_path / "source"
    archive = source / "archives" / pilot.ARCHIVE
    archive.parent.mkdir(parents=True)
    subjects = list(range(2000))
    random.Random(2026).shuffle(subjects)
    with zipfile.ZipFile(archive, "w") as z:
        for group, subject in enumerate(subjects[:6]):
            for index in range(72):
                raw = io.BytesIO()
                Image.new("RGB", (112, 112), (group, index, 42)).save(raw, format="PNG")
                z.writestr(f"{subject}/{index}.png", raw.getvalue())
    monkeypatch.setattr(pilot, "SPLITS", {"train": (2, 8), "val": (2, 6), "test": (2, 6)})
    monkeypatch.setattr(pilot, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(pilot, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    dest = tmp_path / "first"
    result = pilot.prepare(source, dest, 2026)
    assert result == json.loads((dest / "manifest.json").read_text())
    assert result == pilot.prepare(source, tmp_path / "second", 2026)
    assert result["duplicates_skipped"] == 0
    for offset, (split, (_, views)) in enumerate(pilot.SPLITS.items()):
        selected = {int(d.name) for d in (dest / split).iterdir()}
        assert selected == set(subjects[2 * offset : 2 * offset + 2])
        for identity in (dest / split).iterdir():
            blocks = [int(f.stem) // 18 for f in identity.glob("*.png")]
            assert len(blocks) == views
            assert set(blocks) == {0, 1, 2, 3}
            assert max(blocks.count(i) for i in range(4)) == 2
    with pytest.raises(FileExistsError):
        pilot.prepare(source, dest, 2026)
    monkeypatch.setattr(pilot, "ARCHIVE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        pilot.prepare(source, tmp_path / "third", 2026)
    assert not (tmp_path / "third").exists()
