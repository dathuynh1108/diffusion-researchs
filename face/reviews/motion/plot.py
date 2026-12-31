"""Render identification and verification from the public MS1MV2 score tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
INK = "#122c41"
MUTED = "#405b6e"
GRID = "#dbe5eb"
ENCODERS = (
    ("mbf", "MobileFaceNet", "#00786e", "o"),
    ("a0", "DigiFace A0", "#6551a4", "D"),
)


def table(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return {(row["model"], row["method"]): row for row in csv.DictReader(stream)}


def signed(x, decimals=1):
    return f"{x:+.{decimals}f}".replace("-", "−") if x else f"{x:.{decimals}f}"


def identification(ax, folder):
    records = table(folder, "identification")
    methods = {
        "mean": "Two-photo mean",
        "signed_only": "Signed change",
        "random_sign_only": "Random sign",
        "wrong_person_only": "Wrong person",
    }
    ax.set_title("A    Identification from one signal", loc="left", pad=26)
    ax.set(xlim=(-3, 104), ylim=(3.45, -0.45), xticks=[0, 25, 50, 75, 100])
    ax.set_yticks(range(len(methods)), labels=methods.values())
    ax.set_xlabel("Rank-1 accuracy among 1,000 candidates (%)", labelpad=10)
    for i, method in enumerate(methods):
        for j, (model, _, color, marker) in enumerate(ENCODERS):
            row = records[model, method]
            hit = 100 * int(row["hits"]) / int(row["queries"])
            y = i + (j - 0.5) * 0.40
            ax.hlines(y, 0, hit, colors=color, linewidth=2, alpha=0.48)
            ax.scatter(hit, y, color=color, marker=marker, s=65, zorder=3, edgecolor="white")
            dx = -8 if hit > 80 else 8
            ax.annotate(
                f"{hit:.2f}%",
                (hit, y),
                xytext=(dx, 0),
                textcoords="offset points",
                color=color,
                ha="right" if dx < 0 else "left",
                va="center",
                weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
            )


def verification(ax, folder):
    verify = table(folder, "verification")
    bounds = table(folder, "uncertainty")
    roc = table(folder, "roc")
    ax.set_title("B    Adding signed change to the mean", loc="left", pad=26)
    ax.set(xlim=(-0.55, 3.2), ylim=(3.45, -0.45), xticks=[-0.5, 0, 1, 2, 3])
    ax.set_xticklabels(["−0.5", "0", "+1", "+2", "+3"])
    ax.set_yticks([0.5, 2.5], labels=["Selected λ", "Fixed λ = 0.1"])
    ax.set_xlabel("Change in true accept rate (percentage points)", labelpad=10)
    ax.axvline(0, lw=1.4, color=INK)
    ax.axhline(1.5, color=GRID, linewidth=1)
    for x, label in zip((1.13, 1.40, 1.68), ("Δ TAR", "Δ FA", "ROC Δ"), strict=True):
        ax.text(x, 1.025, label, transform=ax.transAxes, ha="center", weight="bold", fontsize=10)
    for i, method in enumerate(("selected", "signed_010")):
        for j, (model, _, color, marker) in enumerate(ENCODERS):
            key, base = (model, method), (model, "mean")
            change = 100 * (float(verify[key]["tar"]) - float(verify[base]["tar"]))
            fa = int(verify[key]["fa"]) - int(verify[base]["fa"])
            roc_delta = 100 * (float(roc[key]["tar"]) - float(roc[base]["tar"]))
            lo, hi = (100 * float(bounds[key][f"tar_{k}"]) for k in ("low", "high"))
            y = 2 * i + j
            ax.hlines(y, lo, hi, color=color, linewidth=2.5)
            ax.vlines([lo, hi], y - 0.085, y + 0.085, color=color, linewidth=1.5)
            ax.scatter(change, y, s=75, color=color, marker=marker, edgecolor="white", zorder=3)
            for x, value in zip(
                (1.13, 1.40, 1.68), (signed(change), signed(fa, 0), signed(roc_delta)), strict=True
            ):
                ax.text(
                    x,
                    y,
                    value,
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    va="center",
                    ha="center",
                    weight="bold",
                )


def plot(folder):
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.1, 5.9), gridspec_kw={"width_ratios": [1.21, 1]})
    fig.subplots_adjust(left=0.14, right=0.807, bottom=0.28, top=0.705, wspace=0.54)
    fig.text(
        0.034,
        0.925,
        "Signed view changes carry a signal. Fusion gains remain uncertain.",
        weight="bold",
        size=17,
    )
    description = "MS1MV2   /   1,000 test identities"
    if (folder / "fit.csv").exists():
        with (folder / "fit.csv").open(encoding="utf-8", newline="") as stream:
            weights = {
                row["model"]: float(row["weight"])
                for row in csv.DictReader(stream)
                if row["variant"] == "signed" and row["selected"] == "True"
            }
        description += (
            f"   /   Selected weight λ = {weights['mbf']:g} for MobileFaceNet"
            f" and {weights['a0']:g} for A0"
        )
    fig.text(0.034, 0.86, description, size=11, color=MUTED)
    handles = [
        Line2D([], [], linestyle="", color=color, label=label, marker=marker, markersize=8)
        for _, label, color, marker in ENCODERS
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="center right",
        bbox_to_anchor=(0.98, 0.871),
        columnspacing=1.5,
        handletextpad=0.25,
    )
    identification(axes[0], folder)
    verification(axes[1], folder)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.85)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, pad=6)
    footer = (
        "A    Both search directions contribute 2,000 queries in total. Signed change uses the two images ordered by facial landmark offset.",
        "B    Each score uses a separate cutoff calibrated at 0.1% FAR. Lines show paired 95% bootstrap intervals for the TAR change.",
        "Δ FA counts extra false accepts among 999,000 impostor pairs. ROC Δ is the TAR change in points at 999 false accepts for both scores.",
    )
    for i, line in enumerate(footer):
        fig.text(0.034, 0.134 - 0.05 * i, line, size=10.3, color=MUTED)
    fig.savefig(ROOT / "evidence.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "scores")
    plot(parser.parse_args().scores)
