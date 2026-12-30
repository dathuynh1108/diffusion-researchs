"""Small, opaque local fixtures only. No real studies or archives are accessed."""

import hashlib
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from face import transfer


def put(path, content=b"fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def link(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.symlink_to(source, target_is_directory=source.is_dir())
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        # Windows can allow directory junctions without symlink privileges.
        if source.is_file():
            return False
        import _winapi

        _winapi.CreateJunction(str(source), str(path))
    return True


def test_cli_roundtrip_and_allowlist(tmp_path):
    root, dest = tmp_path / "src", tmp_path / "dest"
    manifest = tmp_path / "face.local.json"
    eligible = {
        "runs/benchmarks/means.csv": "benchmarks",
        "runs/face-full/paired_test.py": "benchmarks",
        "runs/face-long/evaluation.json": "benchmarks",
        "runs/face-long/gradient-A5v2-42.json": "benchmarks",
        "runs/face-full/results/A5/seed-44/best.pt": "checkpoints",
        "runs/face-long/results/A5v2/seed-43/epoch-0077.json": "checkpoints",
        "runs/face-long/results/warmup/seed-42/last.pt": "checkpoints",
        "data/face-pilot-v1/train/42/5.png": "data",
        "data/face-long-eval-v1/manifest.json": "data",
        "data/face-long-eval-v1/test/3000/71.png": "data",
        "data/digiface1m/archives/subjects_0-1999_72_imgs.zip": "digiface",
        "data/ms1mv2/faces_emore.zip": "ms1mv2",
        "data/ms1mv2/manifest.json": "ms1mv2",
    }
    for name in eligible:
        put(root / name)
    for excluded in [
        "runs/face-long/transfer/A5v2-43.tar",
        "runs/face-full/source.tar.gz",
        "runs/face-long/cloud-logs/packing.log",
        "runs/face-long/pull.py",
        "runs/face-full/id.txt",
        "runs/face-long/offer.json",
        "runs/benchmarks/endpoint.json",
        "runs/face-long/results/A5v2/seed-42/key",
        "runs/face-long/results/A5/seed-42/best.pt",
        "data/face-pilot-v1/.env",
        "data/face-long-eval-v1/test/3000/notes.png",
        "data/ms1mv2/verify-index.log",
        "data/digiface1m/archives/other.zip",
    ]:
        put(root / excluded)
    for profile in transfer.PROFILES:
        selected = transfer.inventory(root, [profile])
        assert set(selected) == {name for name, group in eligible.items() if group == profile}
    flags = [arg for group in transfer.PROFILES for arg in ("--profile", group)]
    transfer.main(["create", str(manifest), "--root", str(root), *flags])
    report = json.loads(manifest.read_text())
    assert set(report["files"]) == set(eligible)
    expected = {"bytes": 7, "sha256": hashlib.sha256(b"fixture").hexdigest()}
    assert all(record == expected for record in report["files"].values())
    transfer.main(["copy", str(manifest), str(dest), "--root", str(root)])
    transfer.main(["verify", str(manifest), "--root", str(dest)])
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == set(eligible)
    with pytest.raises(FileExistsError):
        transfer.create(root, manifest, ["data"])
    with pytest.raises(FileExistsError):
        transfer.verify(root, manifest, dest)


def test_missing_extra_corrupt_and_empty_profile(tmp_path):
    root, manifest = tmp_path / "src", tmp_path / "manifest.json"
    path = put(root / "runs/benchmarks/means.csv")
    with pytest.raises(ValueError, match="No eligible"):
        transfer.create(root, manifest, ["ms1mv2"])
    transfer.create(root, manifest, ["benchmarks"])
    extra = put(path.with_name("per_seed.csv"))
    with pytest.raises(ValueError, match="unexpected"):
        transfer.verify(root, manifest)
    extra.unlink()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        transfer.verify(root, manifest, tmp_path / "dest")
    assert not (tmp_path / "dest/runs/benchmarks/means.csv").exists()
    with pytest.raises(SystemExit) as exc:
        transfer.main(["verify", str(manifest), "--root", str(root)])
    assert exc.value.code == 1
    path.unlink()
    with pytest.raises(ValueError):
        transfer.verify(root, manifest)


@pytest.mark.parametrize(
    "bad",
    [
        "../outside",
        "runs/../outside",
        "/outside",
        r"C:\outside",
        r"runs\..\outside",
        "runs/face-long/offer.json",
        "runs/benchmarks/means.csv:stream",
    ],
)
def test_manifest_paths_cannot_select_files(tmp_path, bad):
    root, manifest = tmp_path / "src", tmp_path / "manifest.json"
    put(root / "runs/benchmarks/means.csv")
    transfer.create(root, manifest, ["benchmarks"])
    report = json.loads(manifest.read_text())
    report["files"][bad] = report["files"].pop("runs/benchmarks/means.csv")
    manifest.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="invalid path"):
        transfer.verify(root, manifest, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_source_link_and_destination_link_are_rejected(tmp_path):
    root, manifest = tmp_path / "src", tmp_path / "manifest.json"
    outside = put(tmp_path / "private/means.csv")
    file = root / "runs/benchmarks/means.csv"
    if link(file, outside):
        with pytest.raises(ValueError, match="link"):
            transfer.create(root, manifest, ["benchmarks"])
        file.unlink()
    put(file)
    transfer.create(root, manifest, ["benchmarks"])
    link(tmp_path / "alias", root)
    with pytest.raises(ValueError, match="link"):
        transfer.verify(tmp_path / "alias", manifest)
    link(tmp_path / "dest/runs", outside.parent)
    with pytest.raises(ValueError, match="link"):
        transfer.verify(root, manifest, tmp_path / "dest")
    assert not (outside.parent / "benchmarks").exists()


def test_windows_reparse_point_without_symlink_privileges(tmp_path, monkeypatch):
    root = tmp_path / "src"
    put(root / "runs/benchmarks/means.csv")
    original = Path.lstat

    def lstat(path):
        if path == root / "runs":
            return SimpleNamespace(
                st_mode=stat.S_IFDIR,
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
            )
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="reparse"):
        transfer.create(root, tmp_path / "manifest.json", ["benchmarks"])
