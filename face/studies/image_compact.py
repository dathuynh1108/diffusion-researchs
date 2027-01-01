"""Frozen A0 projection controls from IMAGE_COMPACT_PLAN.md."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis import compact_teacher as teacher
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_report as report
from . import image_verify

WIDTH = 128
TRAIN_SHAPE = (1400, 32, 512)
SIZES = (2, 4, 8)
METRICS = ("log_tar", "tar_1000", "far_1000", "tar_10000", "far_10000")


def heads(x, width):
    """Fit to exactly the same rows, changing only the positive support and target."""
    x = np.array(x, dtype=np.float64, copy=True)
    if (
        x.ndim != 3
        or not len(x)
        or x.shape[1] != 32
        or not np.allclose(np.linalg.norm(x, axis=-1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected 32 unit rows per training identity")
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    for name, matrix, offset in teacher.references([x], width):
        if name in ("pca", "lda1"):
            yield name, CompactHead(matrix, offset), None

    for size in SIZES:
        fit = teacher.moments([x.reshape(-1, size, x.shape[-1])])
        mass = next(r["mean_return"] for r in fit.returns if r["method"] == "two")
        for strength in (0, 0.5) if size != 4 else (0,):
            scale = teacher.whitening(fit.total, strength)
            methods = {"keep": "two", "move": "two_move"}
            # For two images, two_cut, uniform and two_move are identical.
            if not strength and size > 2:
                methods.update(cut="two_cut", uniform="uniform")
            for label, key in methods.items():
                name = f"{label}_{size}" + ("_half" if strength else "")
                matrix = teacher.solve(fit.graphs[key], scale, width)
                yield name, CompactHead(matrix, np.zeros(len(matrix))), mass


def comparisons(scores):
    """Apply each difference to the same paired draws, including interactions."""
    for size in SIZES:
        move = scores[f"move_{size}"]
        for control in (f"keep_{size}", "pca", "lda1", "raw"):
            yield f"move_{size} - {control}", move - scores[control]
        if size > 2:
            for other in ("cut", "uniform"):
                yield f"move_{size} - {other}_{size}", move - scores[f"{other}_{size}"]

    def gain(size, suffix=""):
        return scores[f"move_{size}{suffix}"] - scores[f"keep_{size}{suffix}"]

    for size in (2, 8):
        half = gain(size, "_half")
        yield f"move_{size}_half - keep_{size}_half", half
        yield f"gain_{size} - gain_{size}_half", gain(size) - half
    yield "gain_2 - gain_8", gain(2) - gain(8)


def _score(val, test):
    values = image_verify.summarize(val, test, reps=report.DRAWS, seed=report.DRAW_SEED)
    return np.stack([values[k] for k in METRICS])


def _seed(train_path, archive, folder):
    x = np.load(train_path, allow_pickle=False)
    if x.shape != TRAIN_SHAPE or x.dtype != np.float32:
        raise ValueError("Unexpected A0 training features")
    with np.load(archive, allow_pickle=False) as data:
        val, test = data["val"], data["test"]
        if sorted(data.files) != ["test", "val"] or any(
            a.shape != report.SHAPE or a.dtype != np.float32 for a in (val, test)
        ):
            raise ValueError("Unexpected A0 evaluation features")
    scores = {"raw": _score(val, test)}
    returns = {}
    folder.mkdir(parents=True, exist_ok=False)
    for name, head, mass in heads(x, WIDTH):
        path = folder / f"{name}.npz"
        head.save(path)
        loaded = CompactHead.load(path)
        scores[name] = _score(loaded.encode(val), loaded.encode(test))
        returns[name] = mass
    return scores, returns


def _rows(name, draws):
    for seed, values in zip(
        (*report.SEEDS, "mean"), (*draws, draws.mean(axis=0)), strict=True
    ):
        row = {"method": name, "seed": seed}
        for key, v in zip(METRICS, values, strict=True):
            row[key] = v[0]
            row[key + "_lo"], row[key + "_hi"] = np.quantile(v[1:], [0.025, 0.975])
        yield row


def _write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(fit: Path, embeddings: Path, heads_dir: Path, out: Path):
    if heads_dir.exists() or out.exists():
        raise FileExistsError("Use fresh head and report directories")
    by_seed, mass = {}, {}
    for seed in report.SEEDS:
        name = f"seed-{seed}"
        by_seed[seed], mass[seed] = _seed(
            fit / f"{name}.npy", embeddings / name / "A0.npz", heads_dir / name
        )
        print(f"Scored {name}", flush=True)
    panels = {
        name: np.stack([by_seed[s][name] for s in report.SEEDS])
        for name in by_seed[report.SEEDS[0]]
    }
    metrics = []
    for name, draws in panels.items():
        for row in _rows(name, draws):
            seed = row["seed"]
            row["teacher_return2"] = mass.get(seed, {}).get(name)
            metrics.append(row)
    contrasts = [row for name, diff in comparisons(panels) for row in _rows(name, diff)]
    out.mkdir(parents=True)
    _write(out / "metrics.csv", metrics)
    _write(out / "contrasts.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("fit", "embeddings", "heads-dir", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    run(**vars(parser.parse_args()))
