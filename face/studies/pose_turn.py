"""Cross-series pose interpolation and transported tangent diagnostics."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import pose_detection as source
from . import pose_fei as fei
from .connectivity_eval import _write
from .pose_data import ROOT, encode, mbf_net
from .pose_fei_local import frozen_model
from .pose_templates import arcs, unit
from .score import require


def crops():
    import cv2
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    cv2.setNumThreads(1)
    with fei.verified(fei.ROOT / "buffalo_sc.zip", fei.BUFFALO) as z:
        net = ort.InferenceSession(
            z.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )
    seen = set()
    images = []
    for i, (angle, raw, _) in enumerate(source.views()):
        require(angle == abs(source.PANS[i % 13]), "Unexpected image order")
        rgb = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        seen.add(hashlib.sha256(rgb.tobytes()).digest())
        canvas = np.zeros((640, 640, 3), dtype=np.uint8)
        canvas[:480] = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
        x = (canvas.astype(np.float32) - 127.5) / 128
        out = net.run(None, {"input.1": x.transpose(2, 0, 1)[None]})
        score, points = fei.detect(out)
        require(points is not None and score == source.proposal(out)[0], "Different detection")
        transform, _ = fei.geometry(points)
        images.append(cv2.warpAffine(canvas, transform, (112, 112), flags=cv2.INTER_LINEAR))
    require(len(images) == 390 and len(seen) == 390, "Repeated pixels")
    return np.stack(images)


def towards(x, y):
    """Log map at x to y on the unit sphere."""
    c = np.sum(x * y, axis=-1, keepdims=True).clip(-1, 1)
    require(np.all(c > -1 + 1e-9), "Antipodal points")
    theta = np.arccos(c)
    return (y - c * x) / np.sinc(theta / np.pi)


def transport(v, x, pole):
    """Parallel transport from x to a common pole along the shortest great circle."""
    d = 1 + (x * pole).sum(-1, keepdims=True)
    require(np.all(d > 1e-9), "Ambiguous transport")
    return v - (v * pole).sum(-1, keepdims=True) * (x + pole) / d


def pose_scores(q, refs, angle):
    left, mid, right = [refs[:, i] for i in range(3)]
    a, b, c = arcs(q, left, mid), arcs(q, mid, right), arcs(q, left, right)
    v = towards(mid, right if angle > 0 else left) * min(1, abs(angle) / 60)
    r = np.linalg.norm(v, axis=1, keepdims=True)
    return {
        "frontal": q @ mid.T,
        "mean": q @ unit(refs.mean(1)).T,
        "best": np.maximum.reduce([q @ x.T for x in (left, mid, right)]),
        "ordered": np.maximum(a, b),
        "left_center": np.maximum(a, c),
        "right_center": np.maximum(b, c),
        "known_angle": q @ (mid * np.cos(r) + v * np.sinc(r / np.pi)).T,
    }


def stats(matrix):
    pos = matrix.diagonal()
    neg = np.where(np.eye(len(matrix), dtype=bool), -np.inf, matrix)
    other = neg[np.isfinite(neg)]
    top = matrix.max(1)
    credit = (pos == top) / (matrix == top[:, None]).sum(1)
    return np.column_stack((credit, pos, other.reshape(len(matrix), -1).mean(1), pos - neg.max(1)))


def summarize(parts):
    for (kind, method), group in parts.items():
        rows = np.concatenate(group, axis=0)
        rank, match, other, margin = rows.mean(0)
        yield {
            "condition": kind,
            "method": method,
            "decisions": len(rows),
            "correct": rows[:, 0].sum(),
            "rank1": rank,
            "genuine": match,
            "other": other,
            "margin": margin,
        }


def analyze(z):
    require(z.shape[:3] == (15, 2, 13), "Expected 15 participants, two series and 13 angles")
    f = z[:, :, 6]
    pole = unit(f.mean((0, 1)))
    moving = {}
    for i, angle in enumerate(source.PANS):
        if angle:
            moving[angle] = unit(transport(towards(f, z[:, :, i]), f, pole))
    tests = defaultdict(list)
    directions = defaultdict(list)
    # Exploratory check for contamination from using a frontal reference.
    # Compare the two sides within each capture before matching across series.
    for step in range(1, 7):
        angle = step * 15
        for name, direction in (
            ("tangent_difference", unit(moving[angle] - moving[-angle])),
            ("raw_difference", unit(z[:, :, 6 + step] - z[:, :, 6 - step])),
        ):
            matrix = direction[:, 0] @ direction[:, 1].T
            directions[str(angle), name].extend([stats(matrix), stats(matrix.T)])
    for i, angle in enumerate(source.PANS):
        if not angle:
            continue
        for s in (0, 1):
            for name, other in (("same_sign", angle), ("opposite_sign", -angle)):
                score = moving[angle][:, s] @ moving[other][:, 1 - s].T
                directions[str(abs(angle)), name].append(stats(score))
            if abs(angle) == 60:
                continue
            refs = z[:, 1 - s][:, [2, 6, 10]]
            for name, matrix in pose_scores(z[:, s, i], refs, angle).items():
                tests["inside" if abs(angle) < 60 else "outside", name].append(stats(matrix))
    return list(summarize(tests)), list(summarize(directions))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    images = crops()
    records = []
    angles = []
    for name, net, device in (("MBF", mbf_net()[0], "cpu"), ("A0_frozen", frozen_model(), "cuda")):
        vectors = unit(encode(images, net, device).astype(float)).reshape(15, 2, 13, 512)
        results, turns = analyze(vectors)
        records.extend({"model": name, **r} for r in results)
        angles.extend({"model": name, **r} for r in turns)
    output.mkdir(parents=True)
    _write(output / "recognition.csv", records)
    _write(output / "directions.csv", angles)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "turn")
    run(**vars(p.parse_args()))
