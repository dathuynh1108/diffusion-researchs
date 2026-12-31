"""Exploratory MPIIFaceGaze day-disjoint repeatability. Exports aggregate scores only."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import pose_fei
from .pose_data import MBF, encode, mbf_net
from .pose_templates import unit
from .pose_turn import stats
from .score import require

ARCHIVE = "237c0bd75bd5454b53c8c5b1cacccd73813e8e0475907a0624cdc547dd085482"
OUTPUT = Path("runs/face-motion-days")
SEED = 8723


@dataclass(frozen=True)
class Frame:
    path: str
    turn: float
    eyes: np.ndarray


def turn_degrees(rotation):
    """Horizontal angle of the face normal. Fix sign globally, not by identity."""
    import cv2

    r = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))[0]
    return -float(np.degrees(np.arctan2(r[0, 2], r[2, 2])))


def endpoints(frames):
    """Trim the most extreme estimate at either end before checking the span."""
    if len(frames) < 10:
        return None
    ordered = sorted(frames, key=lambda f: (f.turn, f.path))
    lo, hi = ordered[1], ordered[-2]
    if not -90 < lo.turn < hi.turn < 90:
        return None
    return (lo, hi) if hi.turn - lo.turn >= 10 else None


def select(source, counts):
    seen = set()
    for person in range(15):
        prefix = f"MPIIFaceGaze/p{person:02}/"
        days = defaultdict(list)
        for line in source.read(prefix + f"p{person:02}.txt").decode().splitlines():
            row = line.split()
            name = prefix + row[0]
            require(
                name not in seen and name in source.NameToInfo,
                "Missing or duplicate image",
            )
            seen.add(name)
            day = int(row[0].split("/")[0].removeprefix("day"))
            eyes = np.asarray(row[3:11], dtype=float).reshape(2, 2, 2).mean(1)
            days[day].append(Frame(name, turn_degrees(row[15:18]), eyes))
            counts["annotations"] += 1
        counts["person_days"] += len(days)
        for day, frames in sorted(days.items()):
            counts["raw_beyond_90"] += sum(abs(f.turn) >= 90 for f in frames)
            counts["days_with_ten"] += int(len(frames) >= 10)
            pair = endpoints(frames)
            if pair is not None:
                counts["eligible_days"] += 1
                yield person, day, pair


def crop(raw, frame, detector, counts, seen):
    import cv2

    rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    fingerprint = hashlib.sha256(rgb.tobytes()).digest()
    if fingerprint in seen:
        counts["pixel_duplicate"] += 1
        return None
    seen.add(fingerprint)
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    canvas = np.zeros((640, 640, 3), np.uint8)
    resized = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    tensor = ((canvas.astype(np.float32) - 127.5) / 128).transpose(2, 0, 1)[None]
    conf, points = pose_fei.detect(detector.run(None, {"input.1": tensor}))
    if points is None:
        counts["miss"] += 1
        return None
    # Do not silently use a bystander's face if several are in the webcam frame.
    distance = np.linalg.norm(frame.eyes[0] - frame.eyes[1])
    if np.linalg.norm(points[:2] / scale - frame.eyes, axis=1).max() > 0.4 * distance:
        counts["eye_mismatch"] += 1
        return None
    transform, proxy = pose_fei.geometry(points / scale)
    return cv2.warpAffine(rgb, transform, (112, 112)), proxy, conf


def collect(source, detector, counts):
    images, keys, gaps, seen = [], [], [], set()
    for person, day, pair in select(source, counts):
        two = [crop(source.read(f.path), f, detector, counts, seen) for f in pair]
        if None in two:
            continue
        (a, pa, ca), (b, pb, cb) = two
        images.extend((a, b))
        counts["max_abs_turn_deg"] = max(counts["max_abs_turn_deg"], *(abs(f.turn) for f in pair))
        keys.append((person, day))
        gaps.append((pair[1].turn - pair[0].turn, pb - pa, cb - ca))
    counts["accepted_days"] = len(keys)
    return np.stack(images), keys, np.asarray(gaps)


def split(keys, edge=False):
    """Use day indices only. A middle day is omitted for an odd count."""
    people = defaultdict(dict)
    for i, (person, day) in enumerate(keys):
        require(day not in people[person], "Repeated day")
        people[person][day] = i
    blocks = []
    for days in people.values():
        ordered = [days[k] for k in sorted(days)]
        if len(days) >= 2:
            n = 1 if edge else len(days) // 2
            blocks.append((ordered[:n], ordered[-n:]))
    return blocks


def pooling(blocks, n):
    weights = np.zeros((2, len(blocks), n))
    for i, (a, b) in enumerate(blocks):
        weights[0, i, a] = 1 / len(a)
        weights[1, i, b] = 1 / len(b)
    return weights


def compare(vectors, weights):
    a, b = unit(weights @ vectors)
    return a @ b.T


def metrics(score):
    rows = np.vstack((stats(score), stats(score.T)))
    rank, match, other, margin = rows.mean(0)
    return np.array([rank, match, other, margin])


def orientation(z, keys):
    """Orient each held-out day, weighting participants equally across the panel."""
    blocks = split(keys)
    require(len(blocks) >= 2, "Need an independent reference")
    changes = unit(z[:, 1] - z[:, 0])
    early = unit(pooling(blocks, len(keys))[0] @ changes)

    def credit(dot):
        return np.mean(0.5 + 0.5 * np.sign(dot))

    rows = []
    for i, (_, later) in enumerate(blocks):
        d = changes[later]
        others = np.delete(early, i, axis=0)
        pooled = unit(others.mean(0))
        rows.append([credit(d @ early[i]), credit(d @ others.T), credit(d @ pooled)])
    own, other, shared = np.asarray(rows).T
    return {
        "late_days": sum(len(b) for _, b in blocks),
        "own": float(own.mean()),
        "other": float(other.mean()),
        "shared": float(shared.mean()),
        "own_beats_shared": int((own > shared).sum()),
        "own_ties_shared": int((own == shared).sum()),
    }


def single_days(z, keys, confidence_gap, draws=512):
    """Resample one day per half per person, with no reuse across halves."""
    blocks = split(keys)
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for _ in range(draws):
        ids = np.array([[rng.choice(side) for side in pair] for pair in blocks])
        lo, hi = z[ids].transpose(2, 0, 1, 3)
        mean, change = unit(hi + lo), unit(hi - lo)
        m = mean[:, 0] @ mean[:, 1].T
        d = change[:, 0] @ change[:, 1].T
        order = np.where(confidence_gap[ids] > 0, -1, 1)
        flip = rng.choice([-1, 1], size=ids.shape)
        scores = (
            m,
            d,
            d * np.outer(order[:, 0], order[:, 1]),
            d * np.outer(flip[:, 0], flip[:, 1]),
            m + 0.1 * d,
        )
        rows.append([metrics(x)[0] for x in scores])
    names = ("mean", "change", "confidence_order", "shuffled_order", "mean_plus_change")
    return {
        "draws": draws,
        "mean_rank1": dict(zip(names, np.mean(rows, axis=0).tolist(), strict=True)),
        "change_rank1_q05_q95": np.quantile(np.array(rows)[:, 1], [0.05, 0.95]).tolist(),
    }


def evaluate(z, keys, confidence_gap, edge, draws=512):
    blocks = split(keys, edge)
    require(len(blocks) >= 8, "Insufficient identities for this check")
    weights = pooling(blocks, len(keys))
    a, b = z[:, 0], z[:, 1]
    d = unit(b - a)
    mean = compare(unit(a + b), weights)
    signed = compare(d, weights)
    conf = compare(d * np.where(confidence_gap[:, None] > 0, -1, 1), weights)
    values = {
        "mean": metrics(mean),
        "change": metrics(signed),
        "absolute_change_score": metrics(np.abs(signed)),
        "confidence_order": metrics(conf),
        "mean_plus_change": metrics(mean + 0.1 * signed),
    }
    rng = np.random.default_rng(SEED)
    randomized = []
    for _ in range(draws):
        flip = rng.choice([-1, 1], size=(len(d), 1))
        randomized.append(metrics(compare(d * flip, weights)))
    values["shuffled_order"] = np.mean(randomized, axis=0)
    return {
        "people": len(blocks),
        "used_days": int(np.count_nonzero(weights)),
        "random_orders": draws,
        "shuffled_rank1_q05_q95": np.quantile(np.array(randomized)[:, 0], [0.05, 0.95]).tolist(),
        "scores": {
            k: dict(zip(("rank1", "same", "other", "margin"), v.tolist(), strict=True))
            for k, v in values.items()
        },
    }


def run():
    import cv2
    import onnxruntime as ort
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with pose_fei.verified(pose_fei.ROOT / "buffalo_sc.zip", pose_fei.BUFFALO) as models:
        detector = ort.InferenceSession(
            models.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )
    counts = Counter(pixel_duplicate=0, eye_mismatch=0, miss=0)
    with pose_fei.verified(pose_fei.ROOT / "MPIIFaceGaze.zip", ARCHIVE) as source:
        images, keys, gaps = collect(source, detector, counts)
    counts["proxy_agrees"] = int((gaps[:, 1] > 0).sum())
    counts["confidence_ties"] = int((gaps[:, 2] == 0).sum())
    print(dict(counts), flush=True)
    require(counts["proxy_agrees"] >= len(keys) * 0.75, "Unreliable turn convention")
    net, version = mbf_net()
    z = encode(images, net, "cpu").astype(float).reshape(-1, 2, 512)
    require(np.allclose(np.linalg.norm(z, axis=-1), 1), "Invalid embeddings")
    result = {
        "source_sha256": ARCHIVE,
        "model_sha256": MBF,
        "versions": {
            "opencv": cv2.__version__,
            "ort": version,
            "numpy": np.__version__,
        },
        "support": dict(counts),
        "accepted_span_deg_q10_median_q90": np.quantile(gaps[:, 0], [0.1, 0.5, 0.9]).tolist(),
        "day_blocks": evaluate(z, keys, gaps[:, 2], False),
        "first_last": evaluate(z, keys, gaps[:, 2], True),
        "sampled_days": single_days(z, keys, gaps[:, 2]),
        "orientation": orientation(z, keys),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
