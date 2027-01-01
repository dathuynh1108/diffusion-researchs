"""CPU fixtures with asymmetric RGB codes and a deterministic ORT test double."""

import hashlib
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from face.data import _Folder
from face.studies import camera_mobile as mobile

OFFSETS = (0, 1, 4, 6, 10, 11, 13, 17)


class ToySession:
    def __init__(self):
        self.sizes = []

    def run(self, names, feed):
        assert names is None and set(feed) == {"input.1"}
        x = feed["input.1"]
        assert x.dtype == np.float32 and x.shape[1:] == (3, 112, 112)
        assert x.flags.c_contiguous
        self.sizes.append(len(x))
        vectors = np.zeros((len(x), 512), dtype=np.float32)
        vectors[:, :3] = x[:, :, 0, 0]
        vectors[:, 3] = x[:, 0, 0, -1]
        vectors[:, 4] = 1.0
        return [vectors]


@pytest.fixture
def sample(tmp_path, monkeypatch):
    data, model, out = (
        tmp_path / "pilot",
        tmp_path / "toy.zip",
        tmp_path / "fit/mobile.npy",
    )
    monkeypatch.setattr(mobile.image_fit_data, "OWNERS", 2)
    for owner in (2, 10):
        dest = data / "train" / str(owner)
        dest.mkdir(parents=True)
        for block in range(4):
            for offset in OFFSETS:
                slot = block * 18 + offset
                image = Image.new("RGB", (112, 112), (255, 0, 0))
                image.putpixel((0, 0), (slot, owner, 192))
                image.save(dest / f"{slot}.png")
    train = _Folder(data / "train", 0, True, False, set(), set())
    monkeypatch.setitem(mobile.PILOT_FINGERPRINTS, "train", train.fingerprint)
    with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("w600k_mbf.onnx", b"toy model")
    monkeypatch.setattr(
        mobile.pose_fei, "BUFFALO", hashlib.sha256(model.read_bytes()).hexdigest()
    )
    session = ToySession()

    def make_session(payload, options, providers):
        assert payload == b"toy model" and providers == ["CPUExecutionProvider"]
        assert options.intra_op_num_threads == 2 and options.inter_op_num_threads == 1
        return session

    ort = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=make_session)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return data, model, out, session


def test_cli_rgb_alignment_order_replay_and_no_overwrite(sample, monkeypatch, capsys):
    data, model, out, session = sample
    args = [
        "camera_mobile",
        "--data",
        str(data),
        "--model",
        str(model),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", args)
    mobile.main()
    assert list(out.parent.iterdir()) == [out]
    z = np.load(out, allow_pickle=False)
    assert z.shape == (2, 32, 512) and z.dtype == np.float32
    assert session.sizes.count(8) == 8 and session.sizes.count(1) == 9
    assert "replay_max_abs=0" in capsys.readouterr().out
    expected = np.zeros_like(z)
    for i, owner in enumerate((10, 2)):
        for j, offset in enumerate(OFFSETS):
            for block in range(4):
                slot = block * 18 + offset
                row = expected[i, 4 * j + block]
                row[:3] = (np.array([slot, owner, 192]) - 127.5) / 127.5
                row[3:5] = 1
                row /= np.linalg.norm(row)
    np.testing.assert_allclose(z, expected, atol=1e-7, rtol=0)
    with pytest.raises(FileExistsError):
        mobile.run(data, model, out)


@pytest.mark.parametrize("issue", ["model", "pixels", "singleton"])
def test_mismatch_is_fatal_before_publication(sample, issue, monkeypatch):
    data, model, out, session = sample
    if issue == "model":
        model.write_bytes(b"changed")
    elif issue == "pixels":
        Image.new("RGB", (112, 112), "yellow").save(data / "train/2/0.png")
    else:
        normal = session.run

        def bad_replay(names, feed):
            vectors = normal(names, feed)[0]
            if len(vectors) == 1:
                vectors[:, 0] += 0.1
            return [vectors]

        monkeypatch.setattr(session, "run", bad_replay)
    with pytest.raises(ValueError, match="checksum|fingerprint|Singleton"):
        mobile.run(data, model, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros((2, 512), np.float32),
        np.full((2, 512), np.nan, np.float32),
        np.ones((2, 512), np.float64),
        np.ones((1, 512), np.float32),
        np.ones((2, 511), np.float32),
    ],
)
def test_invalid_embedding(vectors):
    session = SimpleNamespace(run=lambda names, feed: [vectors])
    rgb = np.zeros((2, 112, 112, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="embedding"):
        mobile._encode(session, rgb)
