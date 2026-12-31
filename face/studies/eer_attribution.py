"""Paired, post-hoc uncertainty of DigiFace EER on the already scored test cohort."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model
from ..data import _Folder
from ..evaluate import extract
from .paired_test import METHODS, _sample, _scores, _split
from .prepare_eval import FRESH_FINGERPRINTS, OFFSETS
from .score import SEEDS, checked_snapshot, panel
from .short_attribution import ARMS, PAIRS


def crossing(far, frr):
    """Find the first FAR >= FRR and interpolate across that tied group."""
    index = (far >= frr).int().argmax(1, keepdim=True)

    def value(a, i):
        return a.gather(1, i).flatten()

    lo = value(far, index - 1)
    hi = value(far, index)
    a = value(frr, index - 1) - lo
    b = hi - value(frr, index)
    return lo + (hi - lo) * a / (a + b)


def _cumulative_rate(indices, weights, denominator, width):
    counts = torch.zeros((len(weights), width), device=weights.device, dtype=torch.long)
    counts.scatter_add_(1, indices.expand(len(weights), -1), weights)
    return counts.cumsum(1).double() / denominator[:, None]


def eer_draws(z, split, samples, device):
    """Aggregate runs of impostors between genuine scores without moving the crossing.

    Within such a run FRR is constant, so the interpolated EER is unchanged.
    Impostors exactly tied with genuine scores join the corresponding positive bin.
    """
    neg, pos = _scores(z, split)
    n = samples[0][2]
    limit = min(n - 1, max(1, n // 10))
    while True:
        boundary = np.partition(neg.ravel(), limit)[limit]
        bins, owner_index = np.unique(pos[pos <= boundary], return_inverse=True)
        owners = split["index"][split["genuine"][0][pos <= boundary]]
        i, j = np.nonzero(neg <= boundary)
        scores = neg[i, j]
        first = np.searchsorted(bins, scores, side="left")
        last = np.searchsorted(bins, scores, side="right")

        # Start at the reject-all point. Odd indices contain negatives only.
        def tensor(a):
            return torch.tensor(a, device=device, dtype=torch.long)

        owner = tensor(owners)
        left, right = tensor(split["index"][i]), tensor(split["index"][j])
        pos_idx, neg_idx = tensor(2 * owner_index + 2), tensor(first + last + 1)
        all_weights = tensor(np.stack([s[0] for s in samples]))
        totals = tensor([s[1:] for s in samples])
        curves = []
        width = 2 * len(bins) + 2
        for w, total in zip(all_weights.split(16), totals.split(16), strict=True):
            far = _cumulative_rate(neg_idx, w[:, left] * w[:, right], total[:, 1], width)
            frr = 1 - _cumulative_rate(pos_idx, w[:, owner], total[:, 0], width)
            if (far[:, -1] < frr[:, -1]).any():
                break
            curves.append(crossing(far, frr))
        else:
            return torch.cat(curves).cpu().numpy()
        if limit == n - 1:
            raise ValueError("Unbracketed EER")
        limit = min(2 * limit, n - 1)


def summarize(results, pairs, epochs):
    out = []
    for m, ref in pairs:
        delta = np.stack([results[m, s] - results[ref, s] for s in SEEDS])
        means = delta.mean(0)
        low, high = np.quantile(means[1:], [0.025, 0.975])
        out.append(
            {
                "epochs": epochs,
                "method": m,
                "control": ref,
                "eer": np.mean([results[m, s][0] for s in SEEDS]),
                "control_eer": np.mean([results[ref, s][0] for s in SEEDS]),
                "delta_eer": means[0],
                "ci95_low": low,
                "ci95_high": high,
                **{f"delta_{s}": delta[i, 0] for i, s in enumerate(SEEDS)},
            }
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/face-long-eval-v1"))
    p.add_argument("--long", type=Path, default=Path("runs/face-long"))
    p.add_argument("--short", type=Path, default=Path("runs/face-full"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    ds = _Folder(args.data / "test", OFFSETS["test"], False, False, set(), set(), cache_rgb=True)
    if ds.fingerprint != FRESH_FINGERPRINTS["test"]:
        raise ValueError("Wrong test cohort")
    split = _split(ds.labels)
    rng = np.random.default_rng(101)
    samples = [_sample(split["sizes"], None)] + [_sample(split["sizes"], rng) for _ in range(1000)]
    rows = []
    long_pairs = [(m, "A0") for m in METHODS if m != "A0"] + [("A5v2", "A3")]
    for epochs, root, methods, pairs in [
        (77, args.long, METHODS, long_pairs),
        (30, args.short, ARMS, PAIRS),
    ]:
        results = {}
        for m, seed, e, path, run in panel(root, methods, SEEDS, epochs):
            net = inference_model(checked_snapshot(path, run, e)).to(args.device)
            z, y = extract(net, ds, args.device, 128)
            del net
            if y.tolist() != ds.labels:
                raise ValueError("Unexpected ordering")
            values = eer_draws(z, split, samples, args.device)
            results[m, seed] = values
            print(epochs, m, seed, round(values[0] * 100, 5), flush=True)
        rows += summarize(results, pairs, epochs)
        for r in rows:
            if r["epochs"] == epochs:
                print(
                    r["method"],
                    r["control"],
                    *[round(100 * r[k], 4) for k in ("delta_eer", "ci95_low", "ci95_high")],
                    flush=True,
                )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
