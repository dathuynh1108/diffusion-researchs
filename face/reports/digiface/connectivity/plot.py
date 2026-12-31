"""Recreate the figure from aggregate CSVs with Matplotlib."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, SOFT, TEAL, RED = "#162F46", "#536C7F", "#006E65", "#AF431E"
LABELS = {
    "cosine": "Direct cosine",
    "h2": "2-hop",
    "h3": "3-hop",
    "weighted_centroid": "Weighted centroid",
}


def points():
    with (ROOT / "metrics.csv").open() as f:
        primary = {
            (r["method"], r["gallery"]): 100 * float(r["accuracy"])
            for r in csv.DictReader(f)
            if r["set"] == "nearest"
        }
    with (ROOT / "crossover.csv").open() as f:
        swap = list(csv.DictReader(f))
    covered = [(primary[key, "external"], primary[key, "covered"]) for key in LABELS]
    paired = [
        [
            100 * mean(float(row[col]) for row in swap if row["method"] == key)
            for col in ("impostor_only", "genuine_only")
        ]
        for key in LABELS
    ]
    return covered, paired


def main():
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.75), dpi=155)
    fig.subplots_adjust(left=0.21, right=0.95, top=0.79, bottom=0.11, hspace=0.86)
    fig.text(
        0.038, 0.934, "Which people have reference images?", fontsize=19, weight="bold", color=INK
    )
    fig.text(
        0.038,
        0.883,
        "DigiFace   /   Frozen ArcFace   /   Positive ranked above impostor, mean across 25 panels",
        fontsize=11,
        color=SOFT,
    )
    for ax, values, heading, left, right in zip(
        axes,
        points(),
        ("E1 and E2   ·   23,944 near ties", "Follow-up   ·   12,059 identical triples"),
        ("Neither person", "Only the impostor"),
        ("Both people", "Only the genuine person"),
        strict=True,
    ):
        ax.set_xlim(0, 104)
        ax.set_ylim(-0.55, 3.55)
        ax.set_xticks(range(0, 101, 20), [f"{n}%" for n in range(0, 101, 20)])
        ax.set_yticks(range(3, -1, -1), LABELS.values())
        ax.tick_params(length=0, axis="x", colors=SOFT, labelsize=9, pad=4)
        ax.tick_params(length=0, axis="y", colors=INK, labelsize=11, pad=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E4EBEF", lw=1, zorder=0)
        ax.text(-0.23, 1.14, heading, transform=ax.transAxes, color=INK, fontsize=11, weight="bold")
        ax.text(0.36, 1.14, "●  " + left, transform=ax.transAxes, color=RED, fontsize=10)
        ax.text(0.66, 1.14, "●  " + right, transform=ax.transAxes, color=TEAL, fontsize=10)
        for y, (lo, hi) in zip(range(3, -1, -1), values, strict=True):
            if lo == hi:
                ax.scatter([lo], [y], s=60, c=INK, zorder=3)
                ax.text(lo + 2, y, f"{lo:.2f}", va="center", color=INK, fontsize=10)
                continue
            ax.plot([lo, hi], [y, y], color="#ADC0C9", lw=2, zorder=2)
            ax.scatter([lo, hi], [y, y], c=[RED, TEAL], s=67, zorder=3)
            for score, side, shade in ((lo, -1, RED), (hi, 1, TEAL)):
                ax.text(
                    score + 2 * side,
                    y,
                    f"{score:.2f}",
                    ha="left" if side > 0 else "right",
                    va="center",
                    color=shade,
                    fontsize=10,
                    weight="bold",
                )
    fig.text(
        0.038,
        0.015,
        "The dark marker is unchanged across galleries. Scores are ranking accuracies on selected triples.",
        color=SOFT,
        fontsize=9,
    )
    fig.savefig(ROOT / "ranking.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
