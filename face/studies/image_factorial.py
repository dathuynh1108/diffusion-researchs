"""Compare late objectives under two different training histories.

A source-qualified name such as on_A3 means ArcFace through epoch 30 and
A3 thereafter. Interactions subtract the late effect after A0 from the same
late effect after A5v2. All arithmetic pairs the same seed and owner draws.
Only aggregate metrics and contrasts leave the evaluator.
"""

import argparse
import csv
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import image_report, image_verify, paired_test

SEEDS = image_report.SEEDS
METRICS = image_report.METRICS
ON_ARMS = ("A0", "A3", "A5v2", "U")
EFFECTS = {
    "graph": ("A5v2", "A0"),
    "kl": ("A5v2", "A3"),
    "mass": ("A3", "A0"),
}


def _paths(folder, arms):
    paths = {}
    for arm in arms:
        files = [folder / f"seed-{seed}" / f"{arm}.npz" for seed in SEEDS]
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
        paths[arm] = files
    return paths


def _check_replay(original, replay, seed):
    """Require identical dtype, shape and bytes for each array, not ZIP metadata."""
    with (
        np.load(original, allow_pickle=False) as a,
        np.load(replay, allow_pickle=False) as b,
    ):
        if sorted(a.files) != ["test", "val"] or sorted(b.files) != ["test", "val"]:
            raise ValueError(f"Expected A0 val and test for seed {seed}")
        for split in ("val", "test"):
            x, y = np.ascontiguousarray(a[split]), np.ascontiguousarray(b[split])
            if (
                x.dtype != y.dtype
                or x.shape != y.shape
                or not np.array_equal(x.view(np.uint8), y.view(np.uint8))
            ):
                raise ValueError(f"A0 replay mismatch for seed {seed} on {split}")
            del x, y


def _cache_path(cache, path, reps, five):
    """Invalidate cached aggregate draws when the export or scorer changes."""
    shape = image_report.FIVE_SHAPE if five else image_report.SHAPE
    options = (shape, METRICS, reps, image_report.DRAW_SEED, np.__version__)
    digest = hashlib.sha256(repr(options).encode())
    for source in (
        path,
        image_report.__file__,
        image_verify.__file__,
        paired_test.__file__,
    ):
        with Path(source).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return cache / f"{digest.hexdigest()}.npy"


def _draws(path, reps, five, cache):
    dest = _cache_path(cache, path, reps, five) if cache is not None else None
    if dest is not None and dest.is_file():
        values = np.load(dest, allow_pickle=False)
    else:
        curves = image_report._score(path, reps, five)
        values = np.stack([curves[key] for key in METRICS])
    if values.shape != (len(METRICS), reps + 1) or not np.isfinite(values).all():
        raise ValueError(f"Invalid aggregate draws for {path.name}")
    if dest is not None and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / dest.name
            np.save(stage, values, allow_pickle=False)
            stage.replace(dest)
    return values


def score_on(on: Path, *, reps=1000, five=False, cache=None):
    """Return all four required on_* arrays [seed,metric,draw]."""
    if not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    files = _paths(on, ON_ARMS)
    return {
        f"on_{arm}": np.stack([_draws(path, reps, five, cache) for path in paths])
        for arm, paths in files.items()
    }


def _score_all(on, original, late, reps, five, cache):
    if (original is None) != (late is None):
        raise ValueError("Supply both --original and --late or neither")
    if original is None:
        return score_on(on, reps=reps, five=five, cache=cache)
    if len({p.resolve() for p in (on, original, late)}) != 3:
        raise ValueError("Expected distinct on, original and late directories")
    full = _paths(original, ("A0", "A5v2", "U"))
    switched = _paths(late, ("A0", "A3"))
    replay = _paths(on, ("A0",))
    for seed, base, new in zip(SEEDS, full["A0"], replay["A0"], strict=True):
        _check_replay(base, new, seed)
    scores = score_on(on, reps=reps, five=five, cache=cache)
    # The replay check licenses exact reuse, including all bootstrap draws.
    scores["original_A0"] = scores["on_A0"]
    for source, files in (("original", full), ("late", switched)):
        for arm, paths in files.items():
            key = f"{source}_{arm}"
            if key != "original_A0":
                scores[key] = np.stack(
                    [_draws(path, reps, five, cache) for path in paths]
                )
    return scores


def _contrasts(scores):
    for name, (treatment, control) in EFFECTS.items():
        a, b = f"on_{treatment}", f"on_{control}"
        effect = scores[a] - scores[b]
        yield f"on_{name}", a, b, effect
        if "original_A0" in scores:
            c = "original_A5v2" if treatment == "A5v2" else "late_A3"
            d = f"late_{control}"
            prior = scores[c] - scores[d]
            yield f"after_a5_{name}", c, d, prior
            yield f"interaction_{name}", f"{c}-{d}", f"{a}-{b}", prior - effect
    yield "on_a5_vs_u", "on_A5v2", "on_U", scores["on_A5v2"] - scores["on_U"]
    yield "on_u_vs_off", "on_U", "on_A0", scores["on_U"] - scores["on_A0"]
    if "original_A0" in scores:
        for arm in ("U", "A5v2", "A0"):
            name = f"original_{arm}"
            yield f"on_a5_vs_{name}", "on_A5v2", name, scores["on_A5v2"] - scores[name]


def summaries(scores):
    """Summarize paired arrays. Average effects within each draw before CIs."""
    metrics, contrasts = [], []
    reps = scores["on_A0"].shape[-1] - 1
    context = {"reps": reps, "bootstrap_seed": image_report.DRAW_SEED}
    for key, values in scores.items():
        if (
            reps < 1
            or values.shape != (len(SEEDS), len(METRICS), reps + 1)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Unpaired or invalid draws for {key}")
        source, method = key.split("_")
        for seed, estimates in image_report._estimates(values):
            row = {"method": method, "seed": seed, "source": source, **context}
            for name, (value, low, high) in estimates.items():
                row[name] = value
                row[name + "_ci95_low"] = low
                row[name + "_ci95_high"] = high
            metrics.append(row)
    for label, method, control, diff in _contrasts(scores):
        for seed, estimates in image_report._estimates(diff):
            for i, (metric, (point, low, high)) in enumerate(estimates.items()):
                # Equal differences in integer trial counts can differ by one ulp.
                points = diff[:, i, 0]
                if metric.startswith(("tar_", "far_", "roc_")):
                    points = points.round(14)
                contrasts.append(
                    {
                        "contrast": label,
                        "method": method,
                        "control": control,
                        "seed": seed,
                        **context,
                        "metric": metric,
                        "delta": point,
                        "ci95_low": low,
                        "ci95_high": high,
                        "positive_seeds": int((points > 0).sum())
                        if seed == "mean"
                        else None,
                        "zero_seeds": int((points == 0).sum())
                        if seed == "mean"
                        else None,
                        "negative_seeds": int((points < 0).sum())
                        if seed == "mean"
                        else None,
                    }
                )
    return metrics, contrasts


def run(
    on: Path, out: Path, *, original=None, late=None, five=False, reps=1000, cache=None
):
    if out.exists():
        raise FileExistsError(out)
    if cache is not None and cache.resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep cache outside the aggregate CSV output directory")
    tables = summaries(_score_all(on, original, late, reps, five, cache))
    out.mkdir(parents=True, exist_ok=False)
    for name, table in zip(("metrics", "contrasts"), tables, strict=True):
        with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(table[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table)


def _check_audit(path: Path):
    """Require one successful ArcFace trajectory audit for each paired seed."""
    flags = ("matched_epoch2", "matched_history", "matched_epoch77")
    required = {"seed", "epoch31_max_abs_error", *flags}
    pending = {str(seed) for seed in SEEDS}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise ValueError("Invalid history_audit.csv columns")
        for row in reader:
            seed = row["seed"]
            if seed not in pending or None in row:
                raise ValueError("Expected one audit row per seed 42–45")
            pending.remove(seed)
            for field in flags:
                if row[field] != "True":
                    raise ValueError(f"{field} failed for seed {seed}")
            try:
                exact = Decimal(row["epoch31_max_abs_error"]).is_zero()
            except (InvalidOperation, TypeError) as exc:
                raise ValueError(
                    f"Invalid epoch31_max_abs_error for seed {seed}"
                ) from exc
            if not exact:
                raise ValueError(f"Expected epoch31_max_abs_error=0 for seed {seed}")
    if pending:
        raise ValueError(f"Missing audit seeds {', '.join(sorted(pending))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--late", type=Path)
    parser.add_argument(
        "--audit",
        type=Path,
        help="history_audit.csv required with --original and --late",
    )
    parser.add_argument(
        "--cache", type=Path, help="Optional local cache of aggregate draws"
    )
    parser.add_argument("--five", action="store_true")
    parser.add_argument("--reps", type=int, default=image_report.DRAWS)
    options = vars(parser.parse_args())
    audit = options.pop("audit")
    if (options["original"] is None) != (options["late"] is None):
        parser.error("Supply both --original and --late or neither")
    if options["original"] is not None:
        if audit is None:
            parser.error(
                "--audit history_audit.csv is required with --original and --late"
            )
        try:
            _check_audit(audit)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(f"--audit {exc}")
    run(**options)


if __name__ == "__main__":
    main()
