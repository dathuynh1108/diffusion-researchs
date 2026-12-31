"""Secondary fixed-concentration PSDA and nearest feature line on frozen MBF."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from . import axis_model, axis_panel, motion_templates
from .axis_intervals import Tail, compare
from .axis_study import changes
from .connectivity_eval import _write
from .motion_data import REPLICA
from .score import require


def partition(x, dim):
    """log(C_nu(0)/C_nu(x)) and its derivative, via the positive series in Eq. 3."""
    x = np.asarray(x, dtype=float)
    require(dim >= 2 and np.all(x >= 0), "Invalid dimension or concentration")
    # After i >= max(x), successive terms shrink at least fourfold.
    i = np.arange(1, int(np.ceil(x.max())) + 33)
    shift = np.cumsum(np.log(i * (i + dim / 2 - 1)))
    log_x = np.log(np.maximum(x, 1e-100) / 2)
    terms = log_x[..., None] * (2 * i) - shift
    peak = np.maximum(0, terms.max(-1))
    mass = np.exp(terms - peak[..., None])
    total = np.exp(-peak) + mass.sum(-1)
    rho = (mass @ (2 * i)) / (total * np.where(x > 0, x, 1))
    return peak + np.log(total), np.where(x > 0, rho, 0)


def moment(c, dim):
    """Independent VMF samples with the same latent direction give E[a·b] = rho²."""
    mean = float(np.mean(c))
    require(0 < mean < 1, "No finite positive concentration")
    lo, hi = 0.0, float(dim)
    while partition(hi, dim)[1] < np.sqrt(mean):
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if partition(mid, dim)[1] < np.sqrt(mean):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class PSDA:
    """Uniform latent directions, two enrollment observations and one probe (Eq. 14)."""

    def __init__(self, kappa, dim):
        self.kappa = kappa
        # Cubic Hermite interpolation at spacing 1/2, covering ||a + b + q|| <= 3.
        grid = np.arange(int(np.ceil(6 * kappa)) + 2) / 2
        value, slope = np.empty_like(grid), np.empty_like(grid)
        for i in range(0, len(grid), 128):
            sl = slice(i, i + 128)
            value[sl], slope[sl] = partition(grid[sl], dim)
        step, delta = slope / 2, np.diff(value)
        self.coef = (
            value[:-1],
            step[:-1],
            3 * delta - 2 * step[:-1] - step[1:],
            step[:-1] + step[1:] - 2 * delta,
        )
        self.single = self.log_ratio(kappa)

    def log_ratio(self, x):
        y = 2 * np.asarray(x)
        ix = y.astype(np.intp)
        f = y - ix
        a, b, c, d = self.coef
        return a[ix] + f * (b[ix] + f * (c[ix] + f * d[ix]))

    def score(self, m, radius):
        length = 2 * radius
        offset = self.log_ratio(self.kappa * length) + self.single
        out = np.empty_like(m)
        for i in range(0, len(m), 128):
            sl = slice(i, i + 128)
            norm2 = 1 + length**2 + 2 * length * m[sl]
            out[sl] = self.log_ratio(self.kappa * np.sqrt(np.maximum(0, norm2))) - offset
        return out


def line(m, d, radius):
    """Negative squared Euclidean distance to the unbounded line through a and b."""
    return 2 * radius * m + d**2 - radius**2 - 1


def measure(g, model):
    tails = {
        key: Tail(len(g.center), probes=len(g.queries), far=1e-4)
        for key in ("mean", "spread", "full", "psda", "line")
    }
    radius = np.sqrt((1 + g.similarity) / 2)
    for q in g.queries:
        m, d = q @ g.center.T, q @ g.axis.T
        spread = m - 0.1 * g.similarity
        tails["mean"].add(m)
        tails["spread"].add(spread)
        tails["full"].add(spread + d**2)
        tails["psda"].add(model.score(m, radius))
        tails["line"].add(line(m, d, radius))
    return tails


def report(cal, test):
    for rule, source in (("roc", test), ("cal", cal)):
        hits = {k: t.genuine > source[k].cut() for k, t in test.items()}
        for name, t in test.items():
            cut = source[name].cut()
            far = t.far_at(cut)
            yield {
                "rule": rule,
                "method": name,
                "labels": t.n,
                "queries": t.genuine.size,
                "cut": cut,
                "tar": hits[name].mean(),
                "impostors": t.total,
                "false_accepts": round(far * t.total),
                "far": far,
                **changes(hits[name], hits["mean"]),
            }


def paired(cal, test, repeats=2000, seed=317):
    """Exploratory pointwise contrasts requested after the five-score table."""
    for name, base in (("full", "line"), ("full", "psda"), ("spread", "line")):
        a, b = test[name], test[base]
        matched = a.genuine > a.cut()
        reference = b.genuine > b.cut()
        ca, cb = cal[name].cut(), cal[base].cut()
        yield {
            "method": name,
            "reference": base,
            "draws": repeats,
            "seed": seed,
            **changes(matched, reference),
            "roc_change": matched.mean() - reference.mean(),
            "tar_change": (a.genuine > ca).mean() - (b.genuine > cb).mean(),
            "far_change": a.far_at(ca) - b.far_at(cb),
            **compare(cal[base], cal[name], b, a, repeats=repeats, seed=seed),
        }


def run(output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    fit_meta, geo, x = motion_templates.load()
    fit = axis_model.gallery(x["mbf"], geo, "extent")
    dim = fit.center.shape[-1]
    kappa = moment(fit.similarity, dim)
    model = PSDA(kappa, dim)
    checks = np.linspace(0, 3 * kappa, 513)
    error = float(abs(model.log_ratio(checks) - partition(checks, dim)[0]).max())
    require(error < 1e-8, "VMF interpolation error")
    print("Frozen kappa", kappa, "maximum log-normalizer check error", error, flush=True)
    cal_meta, geo, x = motion_templates.load(REPLICA, replica=True)
    cal = measure(axis_model.gallery(x["mbf"], geo, "extent"), model)
    print("Calibration complete", flush=True)
    test_meta, geo, x = axis_panel.load()
    require(
        test_meta["prior_ordered_rgb_sha256"][:2]
        == [fit_meta["ordered_rgb_sha256"], cal_meta["ordered_rgb_sha256"]],
        "Earlier panel mismatch",
    )
    test = measure(axis_model.gallery(x["mbf"], geo, "extent"), model)
    rows = list(report(cal, test))
    comparisons = list(paired(cal, test))
    output.mkdir(parents=True)
    _write(output / "decisions.csv", rows)
    _write(output / "paired.csv", comparisons)
    write_json(
        output / "metadata.json",
        {
            "model": "mbf",
            "selection": "extent",
            "dimension": dim,
            "fit_labels": len(fit.center),
            "fit_mean_cosine": float(fit.similarity.mean()),
            "kappa": kappa,
            "max_abs_log_ratio_error_on_513_checks": error,
            "calibration_labels": cal["mean"].n,
            "audit_labels": test["mean"].n,
            "panels": [
                {k: record[k] for k in ("permutation_range", "geometry_sha256", "mbf_sha256")}
                for record in (fit_meta, cal_meta, test_meta)
            ],
            "numpy": np.__version__,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
