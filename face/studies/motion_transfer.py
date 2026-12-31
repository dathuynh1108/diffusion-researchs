"""Order by known Pointing'04 pan across repeats and angle magnitudes."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .motion_order import correct, learn_order
from .motion_sides import measures
from .motion_templates import extremes, load, templates, unit
from .pose_turn import crops, encode, frozen_model, mbf_net


def contrast(z, step):
    # Larger nominal pan means smaller horizontal image offset in this dataset.
    lo, hi = z[:, 6 + step], z[:, 6 - step]
    return unit(lo + hi), unit(hi - lo)


def rows(name, z, predict):
    n = len(z)
    for k in range(1, 7):
        m, b = contrast(z[:, 1], k)
        shared = correct(predict(m, b))
        for j in range(1, 7):
            _, a = contrast(z[:, 0], j)
            triplets = np.stack((z[:, 0, [6 + j, 6, 6 - j]], z[:, 1, [6 + k, 6, 6 - k]]), axis=1)
            checks = measures(triplets)
            pair = correct(a @ b.T)
            population = unit(a.sum(0) - a)
            leave_one_out = correct((population * b).sum(1))
            yield {
                "model": name,
                "people": n,
                "reference_pan": j * 15,
                "query_pan": k * 15,
                "own": pair.trace() / n,
                "other": (pair.sum() - pair.trace()) / (n * (n - 1)),
                "other_mean": leave_one_out.mean(),
                "ms1mv2": shared.mean(),
                "same_half": checks["same"][:, 0].mean(),
                "crossed_half": checks["crossed"][:, 0].mean(),
                "same_half_other": checks["same"][:, 1].mean(),
                "crossed_half_other": checks["crossed"][:, 1].mean(),
            }


def run(output):
    _, g, encoders = load()
    keep, idx = extremes(g[:500])
    images = crops()
    results = []
    for name, net, device in [("mbf", mbf_net()[0], "cpu"), ("a0", frozen_model(), "cuda")]:
        fit = templates(encoders[name][:500], g[:500], idx, keep)
        z = unit(encode(images, net, device).astype(float)).reshape(15, 2, 13, 512)
        results.extend(rows(name, z, learn_order(fit)))
    _write(output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/face-motion-v1/transfer.csv"))
    run(**vars(p.parse_args()))
