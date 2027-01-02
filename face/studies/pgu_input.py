"""Prepare local Pgu-Face v1 evaluation inputs only. No recognition or tuning.

Place the five original Pgu-Face_Part archives from Mendeley Data under
data/face-pose/pgu and buffalo_sc.zip in data/face-pose. Requires bsdtar.
Image order follows Salari and Rostami (2016), section 2.1 and table 1.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import pose_fei

SUBJECTS = 224
ARCHIVES = {
    "Pgu-Face_Part1.zip": "3910cc3ae7c2466b51eff097b8db4091e83d30f6b13c95784321d0978c21ccbe",
    "Pgu-Face_Part2.zip": "bfec7172e1ee96cc503f64648d8ccb0cbc584625a6f3bb0f681d5c05fd81ff8e",
    "Pgu-Face_Part3.zip": "dd4b45583bb82a746b251b065ac459ad1ae03cd48f038a6a5e84ad89e82640fe",
    "Pgu-Face_Part4.rar": "d903072d42a114b6cc5542ca7ae1a74f4a09f66b91f15596682bdf6411092559",
    "Pgu-Face_Part5.zip": "a5dcb54fc9ddcdee9fdd6608d4e39f73d75511cec8b539fa5dbb5e55dd0bb457",
}


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _position(name):
    # V1 also spells the prefix "im", "img " and "image ". The two-digit
    # suffix is consistent, including for the nonstandard spellings.
    match = re.fullmatch(
        r"([1-9][0-9]{0,2})/(?:im|img ?|image )0([1-4])\.(?:jpg|JPG)", name
    )
    if not match or int(match[1]) > SUBJECTS:
        raise ValueError("Unexpected Pgu-Face image position")
    return int(match[1]) - 1, int(match[2]) - 1


def _images(folder):
    for name, digest in ARCHIVES.items():
        path = folder / name
        if _sha(path) != digest:
            raise ValueError("Pgu-Face archive checksum mismatch")
        # Convert both ZIP and RAR to a tar stream. Never extract member paths
        # or retain the accompanying personal information files.
        with subprocess.Popen(
            ["bsdtar", "-cf", "-", "@" + str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1 << 20) as src:
                for entry in src:
                    if entry.isdir() or entry.name.lower().endswith(".txt"):
                        continue
                    if not entry.isfile():
                        raise ValueError("Unexpected Pgu-Face member")
                    yield _position(entry.name), src.extractfile(entry).read()
            if proc.wait():
                raise ValueError("Cannot read Pgu-Face archive with bsdtar")


def _detector(data):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    with pose_fei.verified(data / "buffalo_sc.zip", pose_fei.BUFFALO) as models:
        return ort.InferenceSession(
            models.read("det_500m.onnx"), options, providers=["CPUExecutionProvider"]
        )


def _crop(rgb, detector):
    """Use motion_days' variable-resolution preprocessing and FEI's alignment."""
    import cv2

    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(
        rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small
    tensor = ((canvas.astype(np.float32) - 127.5) / 128).transpose(2, 0, 1)[None]
    _, points = pose_fei.detect(detector.run(None, {"input.1": tensor}))
    if points is None:
        return None
    matrix, _ = pose_fei.geometry(points / scale)
    return cv2.warpAffine(rgb, matrix, (112, 112), flags=cv2.INTER_LINEAR)


def _duplicates(digests):
    """Count all unordered duplicate pairs, including both sides in exclusions."""
    groups = defaultdict(list)
    for key, digest in digests.items():
        groups[digest].append(key)
    repeated = [slots for slots in groups.values() if len(slots) > 1]
    owners = {i for slots in repeated for i, _ in slots}
    same = cross = cross_session = 0
    for slots in repeated:
        for (i, a), (j, b) in combinations(slots, 2):
            same += i == j
            cross += i != j
            cross_session += a // 2 != b // 2
    return owners, {
        "extra_images": len(digests) - len(groups),
        "groups": len(repeated),
        "same_owner_pairs": same,
        "cross_owner_pairs": cross,
        "cross_session_pairs": cross_session,
    }


def _extract(images, detector):
    import cv2

    mask = np.zeros((SUBJECTS, 4), dtype=bool)
    crops = np.zeros((*mask.shape, 112, 112, 3), dtype=np.uint8)
    pixels = {}
    files, aligned = set(), {}
    for key, raw in images:
        if key in pixels:
            raise ValueError("Duplicate Pgu-Face image position")
        files.add(hashlib.sha256(raw).digest())
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid Pgu-Face JPEG")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pixels[key] = hashlib.sha256(rgb).digest()
        crop = _crop(rgb, detector)
        if crop is not None:
            if not crop.any():
                raise ValueError("Empty Pgu-Face crop")
            mask[key] = True
            crops[key] = crop
            aligned[key] = hashlib.sha256(crop).digest()

    if len(pixels) != mask.size:
        raise ValueError(f"Missing {mask.size - len(pixels)} Pgu-Face images")
    complete = mask.all(axis=1)
    rgb_rows, rgb_duplicates = _duplicates(pixels)
    crop_rows, crop_duplicates = _duplicates(aligned)
    repeated = rgb_rows | crop_rows
    clean = complete.copy()
    clean[list(repeated)] = False
    audit = {
        "subjects": SUBJECTS,
        "source_images": len(pixels),
        "missing_images": mask.size - len(pixels),
        "duplicate_jpeg": len(pixels) - len(files),
        "duplicate_rgb": rgb_duplicates["extra_images"],
        "duplicate_crops": crop_duplicates["extra_images"],
        "duplicates": {"rgb": rgb_duplicates, "crops": crop_duplicates},
        "duplicate_people": len(repeated),
        "dropped_complete_people": int(complete.sum() - clean.sum()),
        "clean_people": int(clean.sum()),
        "ordered_rgb_hashes_sha256": hashlib.sha256(
            b"".join(pixels[key] for key in sorted(pixels))
        ).hexdigest(),
        "failed_detections": int((~mask).sum()),
        "failures_by_view": (~mask).sum(axis=0).tolist(),
        "complete_people": int(complete.sum()),
        "incomplete_people": int((~complete).sum()),
    }
    return {"crops": crops, "mask": mask, "complete": complete, "clean": clean}, audit


def run(data, out):
    if out.exists():
        raise FileExistsError(out)
    if pose_fei.MIN_SCORE != 0.5:
        raise ValueError("Pgu-Face requires the frozen detector threshold")
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    arrays, audit = _extract(_images(data / "pgu"), _detector(data))
    metadata = {
        **audit,
        "source": "https://data.mendeley.com/datasets/znpyrgbfdr/1",
        "license": "CC BY 4.0",
        "citation": "Salari and Rostami (2016), https://doi.org/10.1016/j.dib.2016.09.002",
        "purpose": "external evaluation only",
        "archive_sha256": ARCHIVES,
        "buffalo_sc_sha256": pose_fei.BUFFALO,
        "order": "numeric subject, img01-02 session 1, img03-04 session 2, without/with sunglasses in each",
        "missing": "failed detections keep a zero RGB slot and mask=False",
        "selection": "complete requires all four detections. clean also excludes all rows in any duplicate decoded RGB or valid crop group",
        "detector": "det_500m top-1, RGB long side 640 INTER_AREA, zero padding bottom/right",
        "threshold": pose_fei.MIN_SCORE,
        "alignment": "five-point similarity on original RGB, 112x112 INTER_LINEAR",
        "versions": {
            "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".pgu-") as tmp:
        stage = Path(tmp)
        for name, array in arrays.items():
            path = stage / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            path.chmod(0o600)
            metadata[name] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "file_sha256": _sha(path),
            }
        (stage / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(out)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=pose_fei.ROOT)
    parser.add_argument("--out", type=Path, default=Path("runs/quality/pgu-clean"))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))
