"""Matched false-accept transfer of frozen two-view scores to held-out webcam days."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .axis_cfp import matrices
from .local_days import read_panel
from .motion_days import ARCHIVE
from .pose_data import MBF, encode
from .pose_fei import BUFFALO, ROOT, verified
from .pose_fei_local import CHECKPOINT_SHA256, frozen_model
from .pose_templates import unit
from .score import require

OUTPUT = Path("face/reviews/robust/days")
METHODS = ("mean", "mean_c", "mean_axis", "full")
SEED = 8723
REPEATS = 100
BOOTSTRAPS = 2000
DENOMINATOR = 100


def roster(blocks, angles, rng=None):
    """Two enrollment days per person. Return flat photo indices and query labels."""
    days = [day for pair in blocks for part in pair for day in part]
    require(len(days) == len(set(days)), "Day reused")
    pairs, probes, labels = [], [], []
    for person, (early, late) in enumerate(blocks):
        require(len(early) >= 2 and late and max(early) < min(late), "Bad day split")
        if rng is None:
            ids = (2 * np.asarray(early)[:, None] + np.arange(2)).ravel()
            first = ids[abs(angles[ids]).argmin()]
            other = ids[ids // 2 != first // 2]
            last = other[abs(angles[other]).argmax()]
            pairs.append((first, last))
        else:
            pair = rng.choice(early, 2, replace=False) * 2 + rng.integers(2, size=2)
            pairs.append(tuple(pair))
        for day in late:
            probes.extend((day * 2, day * 2 + 1))
            labels.extend((person, person))
    return np.array(pairs), np.array(probes), np.array(labels)


def scores(z, roster):
    pairs, probes, _ = roster
    m = matrices(z[probes], z[pairs[:, 0]], z[pairs[:, 1]])
    return {key: m[key] for key in METHODS}


def observations(s, labels, denominator=DENOMINATOR):
    """Use the first excluded impostor, with strict rejection at ties."""
    mask = labels[:, None] == np.arange(s.shape[1])
    pos = s[mask]
    neg = s[~mask]
    require(denominator >= 2 and len(neg) > 0 and np.isfinite(s).all(), "Invalid scores")
    k = len(neg) // denominator
    cutoff = -np.partition(-neg, k)[k]
    accepted = pos > cutoff
    best = s.max(1)
    rank = (pos == best) / (s == best[:, None]).sum(1)
    margin = pos - np.where(mask, -np.inf, s).max(1)
    metrics = np.column_stack((accepted, rank, margin))
    subject = np.stack([metrics[labels == i].mean(0) for i in range(s.shape[1])])
    return (
        {
            "cutoff": float(cutoff),
            "fa": int((neg > cutoff).sum()),
            "ta": int(accepted.sum()),
            "tar": float(accepted.mean()),
            "macro_tar": float(subject[:, 0].mean()),
            "rank1": float(subject[:, 1].mean()),
            "margin": float(subject[:, 2].mean()),
        },
        accepted,
        subject,
    )


def resample_tar(s, labels, weights, denominator=DENOMINATOR):
    """Resample probes and templates together. Copies never create new impostors."""
    i, j = np.nonzero(labels[:, None] != np.arange(s.shape[1]))
    order = np.argsort(-s[i, j])
    i, j = i[order], j[order]
    neg = s[i, j]
    pos = s[np.arange(len(labels)), labels]
    out = []
    for start in range(0, len(weights), 64):
        w = weights[start : start + 64]
        cumulative = np.cumsum(w[:, labels[i]] * w[:, j], axis=1)
        require(np.all(cumulative[:, -1] > 0), "No impostor mass")
        budget = cumulative[:, -1:] // denominator
        cut = neg[(cumulative > budget).argmax(1)]
        accepted = pos[None] > cut[:, None]
        out.extend(np.sum(accepted * w[:, labels], axis=1) / w[:, labels].sum(1))
    return np.asarray(out)


def differences(metric, samples, base, name):
    _, accepted, subjects = metric[name]
    _, ref, prior = metric[base]
    delta = subjects - prior
    out = {"gained": int((accepted & ~ref).sum()), "lost": int((~accepted & ref).sum())}
    for k, label in enumerate(("tar", "rank1", "margin")):
        changes = delta[:, k]
        sampled = samples[name][:, k] - samples[base][:, k]
        point = accepted.mean() - ref.mean() if k == 0 else changes.mean()
        out[label] = {
            "delta": float(point),
            "people_up": int((changes > 1e-12).sum()),
            "people_down": int((changes < -1e-12).sum()),
            "bounds": np.quantile(sampled, [0.025, 0.975]).tolist(),
        }
    return out


def per_template_auc(s, labels):
    """Each fixed template gets equal weight in same-vs-different query concordance."""
    results = []
    for i, column in enumerate(s.T):
        neg = np.sort(column[labels != i])
        pos = column[labels == i]
        wins = np.searchsorted(neg, pos, "left")
        inclusive = np.searchsorted(neg, pos, "right")
        results.append((wins + inclusive).mean() / (2 * len(neg)))
    return float(np.mean(results))


def evaluate(z, blocks, angles, draws=REPEATS, boot=BOOTSTRAPS):
    panel = roster(blocks, angles)
    labels, n = panel[2], len(blocks)
    fixed = scores(z, panel)
    budget = len(labels) * (n - 1) // DENOMINATOR
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=boot)
    while (bad := ((weights > 0).sum(1) < 2)).any():
        weights[bad] = rng.multinomial(n, np.full(n, 1 / n), size=bad.sum())
    methods, samples = {}, {}
    for name, s in fixed.items():
        methods[name] = observations(s, labels)
        row, _, per_subject = methods[name]
        require(row["fa"] == budget, "Boundary tie prevented exact comparison")
        row["fixed_template_auc"] = per_template_auc(s, labels)
        samples[name] = np.column_stack(
            (
                resample_tar(s, labels, weights),
                weights @ per_subject[:, 1:] / n,
            )
        )
    for raw, adjusted in (("mean", "mean_c"), ("mean_axis", "full")):
        require(
            np.array_equal(fixed[raw].argsort(0), fixed[adjusted].argsort(0)),
            "Within-template ranking changed",
        )
    comparison = [(key, "mean") for key in METHODS[1:]] + [("full", "mean_c")]
    paired = {
        f"{key}_vs_{base}": differences(methods, samples, base, key) for key, base in comparison
    }
    rng = np.random.default_rng(SEED + 1)
    random_pairs = []
    for _ in range(draws):
        alt = scores(z, roster(blocks, angles, rng))
        row = {name: observations(s, labels)[0] for name, s in alt.items()}
        require(all(v["fa"] == budget for v in row.values()), "Unexpected repeated FA count")
        random_pairs.append(row)
    repeated = {}
    for key, base in comparison:
        gains = np.array([x[key]["ta"] - x[base]["ta"] for x in random_pairs])
        repeated[f"{key}_vs_{base}"] = {
            "tar_delta": float(gains.mean() / len(labels)),
            "ta_delta_q05_q95": np.quantile(gains, [0.05, 0.95]).tolist(),
            "draws_up": int((gains > 0).sum()),
            "draws_down": int((gains < 0).sum()),
            "rank1_delta": float(
                np.mean([x[key]["rank1"] - x[base]["rank1"] for x in random_pairs])
            ),
            "margin_delta": float(
                np.mean([x[key]["margin"] - x[base]["margin"] for x in random_pairs])
            ),
        }
    return {
        "fixed": {name: out[0] for name, out in methods.items()},
        "paired": paired,
        "different_early_pairs": repeated,
        "draw_mean_tar": {
            name: float(np.mean([d[name]["tar"] for d in random_pairs])) for name in METHODS
        },
    }


def mbf_cpu():
    """Use the same pinned ONNX model with at most two CPU threads."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    with verified(ROOT / "buffalo_sc.zip", BUFFALO) as models:
        raw = models.read("w600k_mbf.onnx")
    require(hashlib.sha256(raw).hexdigest() == MBF, "Different reference encoder")
    model = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    name = model.get_inputs()[0].name

    def infer(x):
        # The archive declares a 1 x 512 output. Respect the fixed batch size.
        v = np.vstack([model.run(None, {name: row[None]})[0] for row in x.numpy()])
        require(v.shape == (len(x), 512) and np.isfinite(v).all(), "Invalid MBF output")
        return torch.nn.functional.normalize(torch.from_numpy(v), dim=1)

    return infer


def run():
    import cv2
    import onnxruntime as ort

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    images, features, blocks = read_panel()
    angles = features[..., 0].ravel()
    pairs, probes, labels = roster(blocks, angles)
    require(len(probes) == 414 and len(pairs) == 15, "Panel changed")
    output = {
        "archive": ARCHIVE,
        "versions": {
            "torch": str(torch.__version__),
            "opencv": cv2.__version__,
            "ort": ort.__version__,
            "numpy": np.__version__,
        },
        "models": {"MBF": MBF, "A0": CHECKPOINT_SHA256},
        "people": len(blocks),
        "probes": len(labels),
        "impostors": len(labels) * (len(blocks) - 1),
        "median_absolute_enrollment_angles": np.median(abs(angles[pairs]), axis=0).tolist(),
        "bootstrap_draws": BOOTSTRAPS,
        "pair_draws": REPEATS,
    }
    for name in ("MBF", "A0"):
        net, device = (mbf_cpu(), "cpu") if name == "MBF" else (frozen_model(), "cuda")
        z = unit(encode(images, net, device).astype(float))
        output[name] = evaluate(z, blocks, angles)
        print(name, output[name]["fixed"], flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
