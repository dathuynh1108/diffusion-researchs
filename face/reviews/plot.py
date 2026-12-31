"""Regenerate the support intervention figure from the public aggregate CSVs."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "intervention" / "disjoint"
METHODS = {
    "cosine": "ArcFace cosine",
    "centroid": "Weighted centroid",
    "h3": "H3",
    "h3_sym": "Symmetric H3",
    "h3_flat": "H3 / candidate mass",
    "h4_unit": "Normalized H4",
}
INK, QUIET = "#152943", "#4e6177"
RED, TEAL = "#b8432d", "#006c6c"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    swaps = read("support.csv")
    rates = {
        (r["method"], r["pool"]): float(r["tar"]) * 100
        for r in read("rates.csv")
        if r["pool"] == r["calibration"]
    }
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": QUIET, "font.size": 11})
    fig = plt.figure(figsize=(13.2, 6.2))
    fig.text(0.035, 0.915, "Extra views can change which face wins", fontsize=22, weight="bold")
    fig.text(
        0.035,
        0.856,
        "DigiFace  •  1,000 held-out identities  •  Frozen ArcFace encoder  •  Seed 43",
        fontsize=12,
        color=QUIET,
    )
    left = fig.add_axes([0.19, 0.181, 0.396, 0.505])
    right = fig.add_axes([0.631, 0.181, 0.336, 0.505])
    fig.text(
        0.035, 0.76, "A    Ranking loss after adding impostor views", fontsize=14, weight="bold"
    )
    fig.text(0.631, 0.76, "B    Verification TAR (%)", fontsize=14, weight="bold")
    fig.legend(
        handles=[
            Patch(color=RED, label="Genuine views absent"),
            Patch(color=TEAL, label="Genuine views present"),
        ],
        frameon=False,
        ncols=2,
        columnspacing=1.5,
        handlelength=1,
        loc="lower left",
        borderaxespad=0,
        bbox_to_anchor=(0.035, 0.684),
        fontsize=10,
    )
    y = np.arange(len(METHODS))
    left.axvline(0, color=INK, lw=1)
    for key, offset, color in [("absent", -0.165, RED), ("genuine", 0.165, TEAL)]:
        values = [
            100 * mean(float(r[key + "_excess_loss"]) for r in swaps if r["method"] == method)
            for method in METHODS
        ]
        left.barh(y + offset, values, height=0.26, color=color)
        for i, value in enumerate(values):
            left.text(
                value + (0.9 if value >= 0 else -0.9),
                i + offset,
                f"{value:+.1f}" if value else "0",
                va="center",
                ha="left" if value >= 0 else "right",
                color=color,
                weight="bold",
                fontsize=10,
            )
    left.set_yticks(y, METHODS.values(), color=INK)
    left.set_xticks([-20, 0, 20, 40])
    left.tick_params(axis="x", labelcolor=QUIET)
    left.set_xlim(-32, 52)
    left.set_ylim(len(y) - 0.5, -0.5)
    left.tick_params(length=0, pad=4)
    left.spines[:].set_visible(False)
    left.set_axisbelow(True)
    left.grid(axis="x", color="#d7e0e7", lw=0.8)
    table = np.array([[rates[m, p] for p in ("covered", "half", "external")] for m in METHODS])
    right.imshow(table, aspect="auto", vmin=0, vmax=100, cmap="Blues")
    for (i, j), rate in np.ndenumerate(table):
        right.text(
            j,
            i,
            f"{rate:.2f}",
            ha="center",
            va="center",
            color="white" if rate > 54 else INK,
            weight="bold",
            fontsize=12,
        )
    right.set_xticks(range(3), ["All IDs", "Half", "External"], color=QUIET)
    right.xaxis.tick_top()
    right.set_yticks([])
    right.tick_params(length=0, pad=5)
    right.spines[:].set_visible(False)
    fig.text(
        0.035,
        0.083,
        "A    Donor minus impostor accuracy in percentage points. Negative values mean improvement.",
        color=QUIET,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.039,
        "B    All pairs with coverage-specific cutoffs from separate identities. Target FAR 0.1%, achieved FAR 0.071–0.112%.",
        color=QUIET,
        fontsize=10,
    )
    fig.savefig(ROOT / "support.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
