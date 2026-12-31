"""Predict aligned embeddings on later MPIIFaceGaze days, using early days only."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import motion_days as days
from . import pose_fei
from .pose_data import MBF, encode, mbf_net
from .pose_fei_local import CHECKPOINT_SHA256, frozen_model
from .pose_templates import unit
from .score import require

OUTPUT = Path("runs/face-local-days")
# Ascending flexibility, starting at the unweighted mean. Scales in degrees and score.
KERNELS = [(yaw, quality) for quality in (np.inf, 0.05) for yaw in (np.inf, 40, 20, 10, 5)]
RIDGE = 16.0
SEED = 8723


def read_panel():
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with pose_fei.verified(pose_fei.ROOT / "buffalo_sc.zip", pose_fei.BUFFALO) as models:
        detector = ort.InferenceSession(
            models.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )
    images, keys, features, seen = [], [], [], set()
    counts = Counter()
    with pose_fei.verified(pose_fei.ROOT / "MPIIFaceGaze.zip", days.ARCHIVE) as source:
        for person, day, pair in days.select(source, counts):
            keys.append((person, day))
            for frame in pair:
                item = days.crop(source.read(frame.path), frame, detector, counts, seen)
                require(item is not None, "Different alignment support")
                crop, _, confidence = item
                images.append(crop)
                features.append((frame.turn, confidence))
    blocks = days.split(keys)
    require(len(blocks) == 15 and len(seen) == 848, "Unexpected panel")
    require(sum(len(a) for a, _ in blocks) == 207, "Unexpected day support")
    return np.stack(images), np.asarray(features).reshape(-1, 2, 2), blocks


def design(raw):
    angle, quality = raw.T
    return np.column_stack((angle / 20, abs(angle) / 20, (quality - 0.8) / 0.1))


def center(x):
    return x - x.mean(axis=0)


def ridge(x, y, penalty=RIDGE):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def population(x, y, leave_out):
    """Give each other person equal total weight, regardless of day count."""
    other = [k for k in range(len(x)) if k != leave_out]
    pooled = [np.vstack([v[k] / np.sqrt(len(v[k])) for k in other]) for v in (x, y)]
    return ridge(*pooled, penalty=0.25)


def donor_order(early):
    """One-to-one derangement matched on support and turn coverage only."""
    from scipy.optimize import linear_sum_assignment

    summary = np.array([[np.log(len(x)), x[:, 0].mean() / 20, x[:, 0].std() / 20] for x in early])
    cost = ((summary[:, None] - summary[None]) ** 2).sum(2)
    np.fill_diagonal(cost, np.inf)
    row, donor = linear_sum_assignment(cost)
    require(np.all(row != donor), "Self donor")
    return donor


def weighted(early, z, query, scale):
    dist = ((query[:, None] - early[None]) / np.asarray(scale)) ** 2
    logits = -0.5 * dist.sum(2)
    return unit(np.exp(logits - logits.max(1, keepdims=True)) @ z)


def validate(early, z):
    """Choose smoothing by genuine cosine on an inner forward split of WHOLE days."""
    n_days = len(early) // 2
    require(n_days >= 2 and n_days * 2 == len(early), "Expected two endpoints per day")
    cut = 2 * (n_days - max(1, n_days // 3))
    return [
        (weighted(early[:cut], z[:cut], early[cut:], scale) * z[cut:]).sum(1).mean()
        for scale in KERNELS
    ]


def predict(early, train, query):
    """Shape [query, candidate, dimension]. Query carries pose and confidence only."""
    require(len(early) == len(train) >= 3, "Need multiple people")
    validation = np.array([validate(f, z) for f, z in zip(early, train, strict=True)])
    donors = donor_order(early)
    centered = [center(design(raw)) for raw in early]
    residuals = [center(z) for z in train]
    rng = np.random.default_rng(SEED)
    output, bandwidths = {}, []
    for i, (raw, z) in enumerate(zip(early, train, strict=True)):
        x = centered[i]
        target = design(query) - design(raw).mean(0)
        base = np.broadcast_to(z.mean(0), (len(query), z.shape[1]))
        slope = population(centered, residuals, i)
        shared = base + target @ slope
        residual = residuals[i] - x @ slope
        donor = donors[i]
        xd = centered[donor]
        donor_slope = ridge(xd, residuals[donor] - xd @ slope)
        shuffled = x.copy()
        # Randomly reverse signed and absolute turn assignments within training days.
        swap = np.repeat(rng.choice([True, False], len(x) // 2), 2)
        shuffled[swap, :2] = x.reshape(-1, 2, 3)[:, ::-1].reshape(-1, 3)[swap, :2]
        # Control for day-level variation while keeping per-image confidence.
        same_view = x.copy()
        same_view[:, :2] = x[:, :2].reshape(-1, 2, 2).mean(1).repeat(2, axis=0)
        best = int(np.delete(validation, i, axis=0).mean(0).argmax())
        bandwidths.append(best)
        estimates = {
            "mean": unit(base),
            "weighted": weighted(raw, z, query, KERNELS[best]),
            "yaw_10": weighted(raw, z, query, (10, np.inf)),
            "shared": unit(shared),
            "personal": unit(shared + target @ ridge(x, residual)),
            "donor": unit(shared + target @ donor_slope),
            "swapped": unit(shared + target @ ridge(shuffled, residual)),
            "same_view": unit(shared + target @ ridge(same_view, residual)),
            "quality_only": unit(shared + target[:, 2:] @ ridge(x[:, 2:], residual)),
        }
        for name, vectors in estimates.items():
            output.setdefault(name, []).append(vectors)
    return {k: np.stack(v, axis=1) for k, v in output.items()}, bandwidths


def scores(z, predicted, groups):
    """Pool probe observations only when the protocol supplies a template."""
    probe = unit(np.stack([z[g].mean(0) for g in groups]))
    gallery = unit(np.stack([predicted[g].mean(0) for g in groups]))
    return np.einsum("qd,qid->qi", probe, gallery)


def by_subject(score, truth):
    """Equal endpoint or template weight within person. Ties get fractional credit."""
    mask = truth[:, None] == np.arange(score.shape[1])
    own = score[mask]
    best = score.max(1)
    rank = (own == best) / (score == best[:, None]).sum(1)
    rival = np.where(mask, -np.inf, score).max(1)
    metrics = np.column_stack((rank, own, rival, own - rival))
    return np.stack([metrics[truth == i].mean(0) for i in range(score.shape[1])])


def summarize(rows):
    baseline = rows["weighted"]
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(baseline), size=(10000, len(baseline)))
    values = {}
    for name, v in rows.items():
        values[name] = dict(zip(("rank1", "cosine", "rival", "margin"), v.mean(0).tolist()))
    paired = {}
    for name, v in rows.items():
        if name == "personal":
            continue
        delta = rows["personal"] - v
        paired[name] = {}
        for index, metric in enumerate(("rank1", "cosine", "rival", "margin")):
            if metric == "rival":
                continue
            d = delta[:, index]
            paired[name][metric] = {
                "delta": float(d.mean()),
                "wins": int((d > 1e-12).sum()),
                "losses": int((d < -1e-12).sum()),
                "interval": np.quantile(d[indices].mean(1), [0.025, 0.975]).tolist(),
            }
    return {"means": values, "personal_minus": paired}


def evaluate(features, embeddings, blocks):
    used = [day for pair in blocks for side in pair for day in side]
    require(len(set(used)) == len(used), "Day reused")
    train_x, train_y, later = [], [], []
    for early, late in blocks:
        require(max(early) < min(late), "Reversed chronological split")
        train_x.append(features[early].reshape(-1, 2))
        train_y.append(embeddings[early].reshape(-1, embeddings.shape[-1]))
        later.append(late)
    indices = np.concatenate(later)
    query = features[indices].reshape(-1, 2)
    estimates, bandwidths = predict(train_x, train_y, query)
    z = embeddings[indices].reshape(-1, embeddings.shape[-1])
    truth = np.repeat(np.arange(len(later)), [2 * len(g) for g in later])
    people = [np.flatnonzero(truth == i) for i in range(len(later))]
    scales = Counter(str(KERNELS[i]) for i in bandwidths)
    result = {"chosen_scales": dict(scales)}
    for protocol, groups in {
        "endpoints": np.arange(len(z))[:, None],
        "first_late_day": [ix[:2] for ix in people],
        "each_day": np.arange(len(z)).reshape(-1, 2),
        "pooled": people,
    }.items():
        labels = np.array([truth[g[0]] for g in groups])
        rows = {
            name: by_subject(scores(z, pred, groups), labels) for name, pred in estimates.items()
        }
        result[protocol] = summarize(rows)
    return result


def run():
    import cv2
    import scipy
    import torch

    torch.set_num_threads(2)
    images, features, blocks = read_panel()
    print("Aligned original panel", flush=True)
    mbf, version = mbf_net()
    report = {
        "source_sha256": days.ARCHIVE,
        "models": {"MBF": MBF, "A0": CHECKPOINT_SHA256},
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "opencv": cv2.__version__,
            "torch": str(torch.__version__),
            "ort": version,
        },
        "people": len(blocks),
        "early_days": sum(len(a) for a, _ in blocks),
        "late_days": sum(len(b) for _, b in blocks),
        "early_days_range": [
            min(len(a) for a, _ in blocks),
            max(len(a) for a, _ in blocks),
        ],
    }
    for name in ("MBF", "A0"):
        net, device = (mbf, "cpu") if name == "MBF" else (frozen_model(), "cuda")
        z = encode(images, net, device).astype(float).reshape(-1, 2, 512)
        require(np.allclose(np.linalg.norm(z, axis=-1), 1), "Bad embedding")
        result = evaluate(features, z, blocks)
        report[name] = result
        print(name, result["endpoints"]["means"], flush=True)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
