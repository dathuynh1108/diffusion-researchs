"""Plot the three frozen MobileFaceNet comparisons at equal false accepts."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK = "#142e45"
MUTED = "#455d70"
TEAL = "#00796b"
RUST = "#ac451f"
COMPARISONS = {
    ("full", "mean"): "Full score vs mean",
    ("spread", "mean"): "Spread vs mean",
    ("full", "spread"): "Full score vs spread",
}


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def plot():
    with (ROOT / "axis" / "paired.csv").open(encoding="utf-8", newline="") as stream:
        rows = {
            (row["method"], row["reference"]): row
            for row in csv.DictReader(stream)
            if row["model"] == "mbf" and row["selection"] == "extent"
        }
    fig, ax = plt.subplots(figsize=(12.1, 4.4))
    fig.subplots_adjust(left=0.19, right=0.615, bottom=0.32, top=0.685)
    fig.text(
        0.033,
        0.899,
        "The full score beats the mean. The extra benefit of direction is uncertain.",
        size=15.8,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.033,
        0.823,
        "MobileFaceNet on MS1MV2   /   3,999 identities   /   31,992 probes   /   12,790 false accepts per score (0.01% FAR)",
        color=MUTED,
        size=11,
    )
    ax.set(xlim=(-0.055, 0.31), ylim=(2.5, -0.5))
    ax.set_xticks([-0.05, 0.0, 0.1, 0.2, 0.3], labels=["−0.05", "0", "+0.10", "+0.20", "+0.30"])
    ax.set_yticks(range(3), labels=COMPARISONS.values())
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#d9e2e9", lw=0.85)
    ax.axvline(0, color=INK, lw=1.5, zorder=1)
    ax.tick_params(length=0, pad=8, labelsize=11, colors=INK)
    ax.set_xlabel(
        "Change in true accept rate (percentage points)", labelpad=9, fontsize=11, color=INK
    )
    centers = (1.295, 1.69)
    for x, label in zip(centers, ("Δ TAR [paired 95% interval]", "Net accepts"), strict=True):
        ax.text(
            x,
            1.075,
            label,
            transform=ax.transAxes,
            ha="center",
            color=INK,
            weight="bold",
            fontsize=10.5,
        )
    for i, key in enumerate(COMPARISONS):
        r = rows[key]
        delta, lo, hi = (100 * float(r[k]) for k in ("roc_change", "roc_low", "roc_high"))
        count = int(r["fix"]) - int(r["broken"])
        if abs(100 * count / 31992 - delta) > 1e-9:
            raise ValueError("Unexpected cohort or score difference")
        crosses = lo <= 0 <= hi
        color = RUST if crosses else TEAL
        ax.hlines(i, lo, hi, color=color, linewidth=3)
        ax.vlines([lo, hi], i - 0.135, i + 0.135, color=color, linewidth=1.8)
        ax.scatter(
            delta, i, marker="D" if crosses else "o", s=84, edgecolor="white", color=color, zorder=3
        )
        interval = f"{signed(delta)}  [{signed(lo)}, {signed(hi)}]"
        for x, label in zip(centers, (interval, f"{count:+d}"), strict=True):
            ax.text(
                x,
                i,
                label,
                transform=ax.get_yaxis_transform(),
                color=color,
                ha="center",
                va="center",
                weight="bold",
                fontsize=11,
            )
    fig.text(
        0.033,
        0.119,
        "All scores use the two photos with the smallest and largest absolute nose offsets. Spread subtracts 0.1 times their cosine from the mean score.",
        size=10.0,
        color=MUTED,
    )
    fig.text(
        0.033,
        0.053,
        "The full score adds the probe’s squared projection onto the direction between those photos. Its interval against spread includes zero.",
        size=10.0,
        color=MUTED,
    )
    fig.savefig(ROOT / "axis_effect.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
