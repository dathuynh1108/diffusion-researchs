"""Pointing'04 zero-tilt detection audit. Read data members in memory only."""

import argparse
import csv
import hashlib
import io
import re
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from .pose_fei import BUFFALO, MIN_SCORE, ROOT, verified

DIGEST = "5629cb428f38c65ba0220f480ea53ba859f56fbfc5a34e7396a981f0485ed209"
SOURCE = ROOT / "headpose" / "HeadPoseImageDatabase.tar.gz"
OUTPUT = Path("face/reviews/manifold/detection/angles.csv")
PANS = range(-90, 91, 15)


def position(name):
    match = re.fullmatch(r"Person(\d{2})/person\1([12])(\d{2})([+-]\d+)([+-]\d+)\.(jpg|txt)", name)
    if not match or not 1 <= int(match[1]) <= 15 or int(match[3]) > 92:
        raise ValueError("Invalid member name")
    if int(match[4]) != 0:
        return None
    pan = int(match[5])
    if pan not in PANS or int(match[3]) != 46 + pan // 15:
        raise ValueError("Inconsistent pose")
    return int(match[1]), int(match[2]), pan


def rectangle(text, filename):
    fields = text.decode("ascii").splitlines()
    if len(fields) != 7 or fields[:3] != [filename, "", "Face"]:
        raise ValueError("Inconsistent face label")
    x, y, w, h = map(int, fields[3:])
    if not (0 <= x < 384 and 0 <= y < 288 and 0 < w <= 384 and 0 < h <= 288):
        raise ValueError("Bad face rectangle")
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def views():
    with SOURCE.open("rb") as stream:
        if (
            SOURCE.stat().st_size != 28512828
            or hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST
        ):
            raise ValueError("Different Pointing archive")
    images, boxes = {}, {}
    with tarfile.open(SOURCE, "r|gz") as archive:
        for member in archive:
            if member.isdir() or member.name.startswith("Front/") or member.name == "README.txt":
                continue
            if not member.isfile() or not 0 < member.size <= 20000:
                raise ValueError("Invalid archive entry")
            key = position(member.name)
            if key is None:
                continue
            content = archive.extractfile(member).read()
            if member.name.endswith(".jpg"):
                with Image.open(io.BytesIO(content), formats=("JPEG",)) as im:
                    if key in images or im.size != (384, 288) or im.mode != "RGB":
                        raise ValueError("Invalid or repeated image")
                    im.verify()
                images[key] = content
            else:
                if key in boxes:
                    raise ValueError("Repeated box")
                boxes[key] = rectangle(content, Path(member.name).stem + ".jpg")
    expected = {(i, s, a) for i in range(1, 16) for s in (1, 2) for a in PANS}
    if images.keys() != expected or boxes.keys() != expected:
        raise ValueError("Incomplete zero-tilt grid")
    for key in sorted(expected):
        yield abs(key[2]), images[key], boxes[key]


def proposal(outputs):
    """Decode only the highest score over two anchors at strides 8, 16, 32."""
    level = max(range(3), key=lambda i: outputs[i].max())
    idx = int(outputs[level].argmax())
    score = float(outputs[level].ravel()[idx])
    if not 0 <= score <= 1:
        raise ValueError("Invalid detector score")
    stride = 8 << level
    y, x = divmod(idx // 2, 640 // stride)
    offsets = outputs[3 + level].reshape(-1, 4)[idx]
    box = [x, y, x, y] + offsets * np.array([-1, -1, 1, 1])
    return score, box * (stride * 384 / 640)


def localization(pred, truth):
    a, b = np.clip([pred, truth], 0, [384, 288, 384, 288])
    if not np.isfinite([a, b]).all() or (a[2:] <= a[:2]).any() or (b[2:] <= b[:2]).any():
        raise ValueError("Empty or invalid accepted box")
    extent = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    area = np.maximum(extent, 0).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - area
    center = (a[:2] + a[2:]) / 2
    return area / union, bool(((b[:2] <= center) & (center <= b[2:])).all())


def summarize(angle, rows):
    found = [localization(pred, truth) for score, pred, truth in rows if score >= MIN_SCORE]
    iou = np.array([v for v, _ in found])
    return {
        "absolute_pan": angle,
        "images": len(rows),
        "accepted": len(found),
        "accepted_center_inside": sum(hit for _, hit in found),
        "accepted_iou50": int((iou >= 0.5).sum()),
        "accepted_median_iou": float(np.median(iou)) if len(iou) else "",
        "acceptance_rate": len(found) / len(rows),
        "center_rate": sum(hit for _, hit in found) / len(rows),
        "iou50_rate": int((iou >= 0.5).sum()) / len(rows),
    }


def run(output=OUTPUT):
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with verified(ROOT / "buffalo_sc.zip", BUFFALO) as models:
        net = ort.InferenceSession(
            models.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )
    groups = {a: [] for a in range(0, 91, 15)}
    for angle, jpeg, truth in views():
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (288, 384, 3):
            raise ValueError("Invalid decoded image")
        canvas = np.zeros((640, 640, 3), dtype=np.uint8)
        canvas[:480] = cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        tensor = (canvas.astype(np.float32) - 127.5) / 128
        outputs = net.run(None, {"input.1": tensor.transpose(2, 0, 1)[None]})
        groups[angle].append((*proposal(outputs), truth))
    rows = [summarize(angle, group) for angle, group in groups.items()]
    rows.append(summarize("all", [entry for group in groups.values() for entry in group]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
