"""Render the fixed two-photo enrollment and scoring contrasts from aggregate CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
INK = "#112e44"
MUTED = "#405b70"
GRID = "#dce5ec"
TEAL = "#00776b"
VIOLET = "#6853a3"
PROBES = {"turned": "Most turned", "first": "First valid", "front": "Most frontal"}
METHODS = {
    "shared": "Shared slope",
    "personal": "Personal slope",
    "local": "Local regression",
    "gaussian": "Gaussian weights",
}


def signed(n):
    return f"{n:+.0f}".replace("-", "−") if n else "0"


def read(name):
    with (ROOT / "scores" / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        records = {}
        for row in csv.DictReader(stream):
            if float(row["target"]) != 1e-4 or row.get("rule", "roc") != "roc":
                continue
            key = (row["model"], row["probe"], row["method"])
            if key in records:
                raise ValueError("Duplicate ROC comparison")
            records[key] = row
    return records


def difference(records, model, probe, method, baseline):
    row = records[model, probe, method]
    base = records[model, probe, baseline]
    if row["baseline"] != baseline or any(
        int(x["fa"]) != 1598 or int(x["genuine"]) != 3999 for x in (row, base)
    ):
        raise ValueError("Changed baseline, cohort or false-accept count")
    return int(row["ta"]) - int(base["ta"])


def enrollment(ax, records):
    ax.set_title("A    Change the enrollment photos", loc="left", pad=39)
    ax.text(
        0,
        1.055,
        "MobileFaceNet   /   Widest pose span vs first two valid photos",
        transform=ax.transAxes,
        color=MUTED,
        size=10.4,
    )
    ax.set(xlim=(-49, 36), xticks=[-40, -20, 0, 20], ylim=(2.42, -0.66))
    ax.set_yticks(range(3), labels=PROBES.values())
    intervals = read("intervals")
    for i, probe in enumerate(PROBES):
        delta = difference(records, "mbf", probe, "span", "random")
        bounds = intervals["mbf", probe, "span"]
        if bounds["baseline"] != "random":
            raise ValueError("Unexpected comparison in the paired intervals")
        n = int(records["mbf", probe, "span"]["genuine"])
        lo, hi = (float(bounds[k]) * n for k in ("roc_low", "roc_high"))
        ax.hlines(i, lo, hi, color=TEAL, linewidth=2.8)
        ax.vlines([lo, hi], i - 0.083, i + 0.083, color=TEAL, linewidth=1.6)
        ax.scatter(delta, i, s=94, edgecolors="white", facecolors=TEAL, zorder=3)
        ax.annotate(
            f"{signed(delta)}   [{signed(lo)}, {signed(hi)}]",
            ((lo + hi) / 2, i),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            color=TEAL,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
    ax.set_xlabel("Change in true accepts vs first two photos", labelpad=10)


def scoring(ax, records):
    ax.set_title("B    Change the score, keep the photos", loc="left", pad=39)
    ax.set(xlim=(-81, 81), xticks=[-60, -30, 0, 30, 60], ylim=(3.42, -0.42))
    ax.set_yticks(range(4), labels=METHODS.values())
    ax.set_xlabel("Change in true accepts vs span mean", labelpad=10)
    for model, name, color, marker, shift in (
        ("mbf", "MobileFaceNet", TEAL, "o", -0.16),
        ("a0", "DigiFace A0", VIOLET, "D", 0.16),
    ):
        for i, method in enumerate(METHODS):
            delta = difference(records, model, "turned", method, "span")
            y = i + shift
            dx = 9 if delta >= 0 else -9
            ax.hlines(y, 0, delta, color=color, linewidth=2.5)
            ax.scatter(
                delta,
                y,
                s=71,
                marker=marker,
                color=color,
                edgecolors="white",
                zorder=3,
                label=name if i == 0 else None,
            )
            ax.annotate(
                signed(delta),
                (delta, y),
                xytext=(dx, 0),
                textcoords="offset points",
                color=color,
                va="center",
                ha="left" if dx > 0 else "right",
                weight="bold",
            )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.012),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handletextpad=0.3,
        columnspacing=1.25,
        fontsize=10.5,
    )


def plot():
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
        }
    )
    records = read("verification")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.9))
    fig.subplots_adjust(left=0.119, right=0.979, top=0.665, bottom=0.259, wspace=0.46)
    fig.text(
        0.036,
        0.92,
        "Two enrollment photos, two separate verification questions",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.036,
        0.858,
        "MS1MV2   /   3,999 probes   /   Each method accepts exactly 1,598 of 15,988,002 impostor pairs (0.01% FAR).",
        fontsize=11,
        color=MUTED,
    )
    enrollment(axes[0], records)
    scoring(axes[1], records)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.85, color=GRID)
        ax.spines[:].set_visible(False)
        ax.axvline(0, color=INK, linewidth=1.1, zorder=1)
        ax.tick_params(colors=MUTED, length=0, pad=6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: signed(value)))
    fig.text(
        0.036,
        0.111,
        "A    Both templates use equal weights. Bars show paired 95% bootstrap intervals. Pose is estimated from landmark offsets.",
        fontsize=10.4,
        color=MUTED,
    )
    spans = [int(records[model, "turned", "span"]["ta"]) for model in ("mbf", "a0")]
    fig.text(
        0.036,
        0.053,
        f"B    Most-turned probes only. The same two span photos give {spans[0]:,} true accepts for MobileFaceNet and {spans[1]:,} for A0 with equal weights.",
        fontsize=10.4,
        color=MUTED,
    )
    fig.savefig(ROOT / "coverage.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
