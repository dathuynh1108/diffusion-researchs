"""Exploratory accidental enrollment mixing on the previous MBF extent panel only."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import axis_model, local_replication
from .connectivity_eval import _write
from .pose_templates import unit
from .score import read, require

PRIOR = Path("face/reviews/local/axis")
METHODS = ("mean", "spread", "full")
ROLES = ("owner", "donor", "unrelated")
SEED = 1949


def shuffle(photos, seed):
    """Refile one random photo per template by a random permutation with no fixed points."""
    n = len(photos)
    require(n > 2 and photos.shape[1] == 2, "Expected at least three two-photo templates")
    rng = np.random.default_rng(seed)
    index = np.arange(n)
    slot = rng.integers(2, size=n)
    donor = rng.permutation(n)
    while (donor == index).any():
        donor = rng.permutation(n)
    result = photos.copy()
    result[index, slot] = photos[donor, slot[donor]]
    return result, donor


def parameters(photos):
    a, b = photos[:, 0], photos[:, 1]
    return unit(a + b), unit(a - b), (a * b).sum(1)


def hits(m, d, c, cuts):
    adjusted = m - 0.1 * c
    return {
        "mean": m > cuts["mean"],
        "spread": adjusted > cuts["spread"],
        "full": adjusted + d**2 > cuts["full"],
    }


def count(photos, mixed, donor, probes, cuts, block=128):
    """Return clean, mixed and jointly accepted counts by method, label and role."""
    n = len(photos)
    require(np.array_equal(np.sort(donor), np.arange(n)), "Invalid assignment")
    require(np.all(donor != np.arange(n)), "A template retained both photos")
    require(probes.shape[1:] == (n, photos.shape[-1]), "Unexpected probes")
    q = probes.reshape(-1, photos.shape[-1])
    out = np.zeros((len(METHODS), n, len(ROLES), 3), dtype=np.int64)
    offsets = n * np.arange(len(probes))[:, None]
    for start in range(0, n, block):
        ix = np.arange(start, min(start + block, n))
        cols = np.arange(len(ix))
        matrices = []
        for template in (photos, mixed):
            mean, axis, c = parameters(template[ix])
            matrices.append(hits(q @ mean.T, q @ axis.T, c, cuts))
        for j, method in enumerate(METHODS):
            clean, changed = (m[method] for m in matrices)
            for k, mask in enumerate((clean, changed, clean & changed)):
                holder = mask[offsets + ix, cols].sum(0)
                accidental = mask[offsets + donor[ix], cols].sum(0)
                unrelated = mask.sum(0) - holder - accidental
                out[j, ix, :, k] = np.column_stack((holder, accidental, unrelated))
    return out


def selected_rates(mixed, donor, probes, cuts):
    """Repeat just the owner and donor comparisons under alternative assignments."""
    center, axis, c = parameters(mixed)
    for role, index in (("owner", np.arange(len(mixed))), ("donor", donor)):
        selected = probes[:, index]
        mean = np.einsum("vnd,nd->vn", selected, center)
        contrast = np.einsum("vnd,nd->vn", selected, axis)
        for method, result in hits(mean, contrast, c, cuts).items():
            yield method, role, int(result.sum()), float(result.mean())


def summarize(records, views, cuts):
    """Condition on the observed probe roster. Resample whole receiving templates."""
    n = records.shape[1]
    draws = np.random.default_rng(1971).integers(n, size=(2000, n), dtype=np.int32)
    for method, counts in zip(METHODS, records, strict=True):
        for i, role in enumerate((*ROLES, "all_impostors")):
            table = counts[:, i] if i < len(ROLES) else counts[:, 1:].sum(1)
            per_label = views * {"unrelated": n - 2, "all_impostors": n - 1}.get(role, 1)
            total = per_label * n
            clean, mixed, both = table.sum(0)
            change = table[:, 1] - table[:, 0]
            low, high = np.quantile(change[draws].mean(1) / per_label, [0.025, 0.975])
            yield {
                "method": method,
                "role": role,
                "cut": cuts[method],
                "comparisons": total,
                "clean_accepts": clean,
                "mixed_accepts": mixed,
                "gained": mixed - both,
                "lost": clean - both,
                "clean_rate": clean / total,
                "mixed_rate": mixed / total,
                "change": (mixed - clean) / total,
                "change_lo": low,
                "change_hi": high,
                "clean_templates_any": int((table[:, 0] > 0).sum()),
                "mixed_templates_any": int((table[:, 1] > 0).sum()),
            }


def mixture(summary, prevalence):
    """Equal template traffic and equal probe traffic across other labels."""
    require(0 <= prevalence <= 1, "Invalid prevalence")
    for key in METHODS:
        roles = {r["role"]: r for r in summary if r["method"] == key}
        owner, other = roles["owner"], roles["all_impostors"]
        rate = (1 - prevalence) * other["clean_rate"] + prevalence * other["mixed_rate"]
        donor = prevalence * roles["donor"]["mixed_accepts"] / other["comparisons"]
        yield {
            "method": key,
            "fraction_mixed": prevalence,
            "owner_tar": (1 - prevalence) * owner["clean_rate"] + prevalence * owner["mixed_rate"],
            "far": rate,
            "false_accepts_per_million": 1e6 * rate,
            "excess_per_million": 1e6 * (rate - other["clean_rate"]),
            "mixed_donor_per_million": 1e6 * donor,
            "mixed_unrelated_per_million": 1e6 * (prevalence * other["mixed_rate"] - donor),
        }


def joint(records, views):
    """How often did one template accept multiple probes from each of two people?"""
    for key, counts in zip(METHODS, records, strict=True):
        paired = counts[:, :2, :2].min(axis=1)
        for minimum in (1, views // 2, views):
            before, after = (paired >= minimum).sum(0)
            yield {
                "method": key,
                "templates": len(paired),
                "minimum_per_person": minimum,
                "clean_both": before,
                "mixed_both": after,
            }


def run(output):
    torch.set_num_threads(2)
    if output.exists():
        raise FileExistsError(output)
    meta, geometry, vectors = local_replication.load()
    prior = read(PRIOR / "metadata.json")
    require(meta == prior["source"], "Changed previous panel")
    g = axis_model.gallery(vectors["mbf"], geometry, "extent")
    del vectors
    with (PRIOR / "decisions.csv").open(encoding="utf-8") as f:
        results = {
            row["method"]: row
            for row in csv.DictReader(f)
            if (row["model"], row["selection"], row["rule"]) == ("mbf", "extent", "cal")
        }
    cuts = {k: float(results[k]["cut"]) for k in METHODS}
    mixed, donor = shuffle(g.photos, SEED)
    records = count(g.photos, mixed, donor, g.queries, cuts)
    summary = list(summarize(records, len(g.queries), cuts))
    for row in summary:
        ref = results[row["method"]]
        if row["role"] in ("owner", "all_impostors"):
            positive = row["role"] == "owner"
            require(
                row["comparisons"] == int(ref["queries" if positive else "impostors"])
                and row["clean_accepts"] == int(ref["correct" if positive else "false_accepts"]),
                "Clean counts do not reproduce published decisions",
            )
    repeats = []
    for seed in range(SEED, SEED + 20):
        mixed, donor = shuffle(g.photos, seed)
        for key, role, accepted, rate in selected_rates(mixed, donor, g.queries, cuts):
            if seed == SEED:
                primary = next(r for r in summary if r["method"] == key and r["role"] == role)
                require(primary["mixed_accepts"] == accepted, "Assignment counts disagree")
            repeats.append(
                {"seed": seed, "method": key, "role": role, "accepts": accepted, "rate": rate}
            )
    projection = [row for p in (0, 0.001, 0.01, 0.05) for row in mixture(summary, p)]
    output.mkdir(parents=True)
    _write(output / "summary.csv", summary)
    _write(output / "prevalence.csv", projection)
    _write(output / "assignments.csv", repeats)
    _write(output / "joint.csv", list(joint(records, len(g.queries))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/robust/mix"))
    run(**vars(parser.parse_args()))
