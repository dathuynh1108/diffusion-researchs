"""The endpoint replay must fail closed on mismatched snapshots and RGB order."""

import json
from pathlib import Path

import pytest

from face.studies import path_replication as replay


def test_pins_original_gallery_and_endpoint_rgb():
    path = Path(__file__).resolve().parents[1] / "reports/digiface/connectivity/metadata.json"
    source = json.loads(path.read_text(encoding="utf-8"))["features"]
    assert set(replay.RGB) == {"external", "views"}
    assert all(replay.RGB[key] == source[key]["ordered_rgb_sha256"] for key in replay.RGB)
    assert set(replay.ENDPOINTS) == {42, 44}
    assert len(set(replay.ENDPOINTS.values()) | {source["checkpoint_sha256"]}) == 3


@pytest.mark.parametrize("seed", [42, 44])
def test_rejects_different_snapshot_before_deserializing(tmp_path, seed):
    folder = tmp_path / "A0" / f"seed-{seed}"
    folder.mkdir(parents=True)
    (folder / "last.pt").write_bytes(b"unrecognized endpoint")
    with pytest.raises(ValueError, match="Unexpected long A0 checkpoint"):
        replay._model(tmp_path, seed)


def test_existing_report_is_untouched(tmp_path):
    with pytest.raises(FileExistsError):
        replay.replay(tmp_path, tmp_path, tmp_path, "cpu")
