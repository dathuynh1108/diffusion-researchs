"""Summarize the locked image study from the original and optional late histories.

CSV rows are per (seed, arm, epoch). The two shared prefix rows are copied
into each arm by image_train.stage. Count them once per seed for total cost.
The probes are means over the first four batches before weighting by beta.
"""

import argparse
import csv
import json
import math
import re
from io import BytesIO
from pathlib import Path

import numpy as np

from .image_report import ARMS, SEEDS

EPOCHS = 77
WARMUP = 2
TRAIN = {"epochs": EPOCHS, "p": 16, "k": 8, "batches_per_epoch": 150}
DEV_EPOCHS = (2, 10, 30, 50, EPOCHS)
DEV_METRICS = ("genuine", "cut", "tar")
METRICS = (
    "lr",
    "updates",
    "seconds",
    "images_sec",
    "peak_bytes",
    "arc",
    "aux",
    "loss",
    "norm",
    "clipped",
    "conditional10",
    "teacher_return2",
    "teacher_return2_sd",
    "teacher_return3",
    "teacher_return3_sd",
    "teacher_return4",
    "teacher_return4_sd",
    "a5_a3_relative",
    "move_cut_relative",
    "move_u_relative",
    "a5_loss",
    "a5_a3_cos",
    "move_cut_cos",
    "move_u_cos",
    "move_u_tv",
    "move_cut_tv",
    "student_return2",
    "leak4",
)


def _history(path, seed, arm):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != "face-v1":
        raise ValueError("Expected a face-v1 history")
    cfg = record.get("config")
    if not isinstance(cfg, dict) or (cfg.get("seed"), cfg.get("experiment")) != (
        seed,
        arm,
    ):
        raise ValueError(f"Expected seed {seed} and arm {arm}")
    train = cfg.get("train")
    if not isinstance(train, dict) or any(train.get(k) != v for k, v in TRAIN.items()):
        raise ValueError("Training schedule differs from the locked study")
    graph = cfg.get("graph")
    if not isinstance(graph, dict) or graph.get("start_epoch") != WARMUP:
        raise ValueError("Expected two shared prefix epochs")
    digest = record.get("prefix")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid shared prefix digest")
    history = record.get("history")
    if not isinstance(history, list) or len(history) != EPOCHS:
        raise ValueError(f"Expected {EPOCHS} epochs for {seed} {arm}")
    return digest, history


def _metric(row, name):
    value = row.get(name)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite metric for {name}")
    return value


def _epoch(row, seed, arm, epoch):
    if (
        not isinstance(row, dict)
        or type(row.get("epoch")) is not int
        or row["epoch"] != epoch
    ):
        raise ValueError(f"Expected epoch {epoch} for {seed} {arm}")
    values = {key: _metric(row, key) for key in METRICS}
    if values["updates"] != TRAIN["batches_per_epoch"] or values["peak_bytes"] < 0:
        raise ValueError("Invalid update count or memory usage")
    if min(values["seconds"], values["images_sec"], values["a5_loss"]) <= 0:
        raise ValueError("Expected positive seconds, throughput and A5v2 probe loss")
    fraction = values["conditional10"] / values["a5_loss"]
    if not math.isfinite(fraction):
        raise ValueError("Nonfinite conditional KL fraction")
    dev = row.get("dev", {})
    observed = epoch in DEV_EPOCHS
    if not isinstance(dev, dict) or ("dev" in row) != observed:
        raise ValueError(f"Unexpected development schedule at epoch {epoch}")
    return {
        "seed": seed,
        "arm": arm,
        "epoch": epoch,
        "shared_prefix": int(epoch <= WARMUP),
        "images": values["updates"] * TRAIN["p"] * TRAIN["k"],
        **values,
        "conditional_fraction": fraction,
        **{
            f"dev_{key}": _metric(dev, key) if observed else None for key in DEV_METRICS
        },
    }


def collect(root: Path):
    """Validate full histories, then return only explicitly allowed aggregates."""
    rows = []
    for seed in SEEDS:
        prefix = None
        for arm in ARMS:
            path = root / f"seed-{seed}" / arm / "history.json"
            digest, history = _history(path, seed, arm)
            current = digest, history[:WARMUP]
            if prefix is not None and prefix != current:
                raise ValueError(f"Different prefix digest or rows for {seed} {arm}")
            prefix = current
            rows.extend(_epoch(row, seed, arm, i) for i, row in enumerate(history, 1))
    return rows


def figure(rows):
    """Render actual time series, without interpolation or synthetic examples."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ink, muted = "#192e47", "#50667f"
    fig = Figure(figsize=(14.6, 8.7), facecolor="white")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.084, right=0.97, top=0.768, bottom=0.17, hspace=0.51, wspace=0.21
    )
    fig.text(
        0.045,
        0.928,
        "Các thành phần hàm mất mát và hướng gradient theo epoch",
        weight="bold",
        fontsize=20,
        color=ink,
    )
    fig.text(
        0.045,
        0.871,
        "DigiFace   /   iResNet-18   /   A5v2 dùng bước 1–4, Move dùng bước 2–4   /   Nét đậm tổng hợp bốn seed 42–45",
        fontsize=12,
        color=muted,
    )
    panels = (
        (
            "A5v2",
            "conditional_fraction",
            "A5v2 · Tỷ trọng 10 × KL có điều kiện trong loss phụ (%)",
            "#14666a",
        ),
        ("A5v2", "a5_a3_cos", "A5v2 · Cosine giữa gradient A5v2 và A3", "#537396"),
        ("Move", "move_cut_cos", "Move · Cosine giữa gradient Move và Cut", "#923d67"),
        ("Move", "move_u_cos", "Move · Cosine giữa gradient Move và U", "#b45322"),
    )
    epochs = np.arange(1, EPOCHS + 1)
    for ax, (arm, key, title, color) in zip(axes.flat, panels, strict=True):
        runs = np.array(
            [
                [r[key] for r in rows if r["arm"] == arm and r["seed"] == seed]
                for seed in SEEDS
            ]
        )
        center = runs.mean(0)
        log_axis = key == "conditional_fraction" and (runs > 0).all()
        if key == "conditional_fraction":
            runs *= 100
            # Use the same pooled ratio as the threshold epochs in the tables.
            weights = np.array(
                [
                    [
                        r["a5_loss"]
                        for r in rows
                        if r["arm"] == arm and r["seed"] == seed
                    ]
                    for seed in SEEDS
                ]
            )
            center = np.average(runs, weights=weights, axis=0)
        ax.axvspan(0.5, WARMUP + 0.5, color="#e3eaf2", zorder=0)
        ax.plot(epochs, runs.T, lw=1, color=color, alpha=0.38)
        ax.plot(epochs, center, lw=2.3, color=color)
        ax.set(xlim=(0.5, EPOCHS + 0.5), xticks=(1, 10, 20, 30, 40, 50, 60, 70, EPOCHS))
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color=ink, pad=12)
        if log_axis:
            ax.set_yscale("log")
            ax.minorticks_off()
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:.7g}".replace(".", ","))
        )
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=10)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#e3ebf3", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Epoch", color=muted, labelpad=6)
    fig.text(
        0.045,
        0.073,
        "Nền xám đánh dấu hai epoch ArcFace chung. Mỗi phép đo dùng bốn lô đầu epoch, trước khi nhân hệ số phụ.",
        color=muted,
        fontsize=11,
    )
    fig.text(
        0.045,
        0.032,
        "Nét mảnh biểu diễn từng seed. Tỷ trọng là tỷ số hai trung bình. Cosine so sánh gradient theo đầu ra của bộ mã hóa.",
        color=muted,
        fontsize=11,
    )
    return fig


def collect_late(root: Path, late: Path):
    """Keep only the additional epochs after the common A5v2 prefix."""
    rows = []
    for seed in SEEDS:
        name = f"seed-{seed}"
        _, parent = _history(root / name / "A5v2/history.json", seed, "A5v2")
        prefix = None
        for arm in ("A3", "A0"):
            digest, history = _history(late / name / arm / "history.json", seed, arm)
            if history[:30] != parent[:30] or prefix not in (None, digest):
                raise ValueError(f"Different epoch 30 prefix for {arm} seed {seed}")
            prefix = digest
            rows.extend(
                _epoch(row, seed, arm, i) for i, row in enumerate(history[30:], 31)
            )
    return rows


def _write(table, rows):
    with table.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root: Path, out: Path, late: Path | None = None):
    rows = collect(root)
    table, plot = out / "curves.csv", out / "curves.png"
    extra = out / "late_curves.csv"
    if table.exists() or plot.exists() or (late is not None and extra.exists()):
        raise FileExistsError("Curve outputs already exist")
    switched = collect_late(root, late) if late is not None else []
    png = BytesIO()
    figure(rows).savefig(png, format="png", dpi=160)
    out.mkdir(parents=True, exist_ok=True)
    _write(table, rows)
    if switched:
        _write(extra, switched)
    with plot.open("xb") as stream:
        stream.write(png.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--late", type=Path)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
