"""Render the FEI view and bridge comparisons from three aggregate CSVs."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK = "#142c40"
MUTED = "#435c70"
TEAL = "#00766f"
BRICK = "#b83b28"
LAYOUTS = {
    "front": "Near front    5, 6",
    "intermediate": "Intermediate    3, 8",
    "profile": "Near profiles    2, 9",
    "same_side": "Same side    2, 4  /  9, 7",
    "opposite_side": "Opposite side    9, 7  /  2, 4",
}


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cosines(folder):
    values = rows(f"{folder}/distances.csv")
    series = []
    for gap in range(1, 10):
        group = [float(row["mean_cosine"]) for row in values if int(row["gap"]) == gap]
        if len(group) != 10 - gap:
            raise ValueError("Incomplete set of view pairs")
        series.append(mean(group))
    return series


def angles(ax):
    ax.set_title("A    Similarity across views", loc="left", pad=39)
    for folder, label, color, marker in (
        ("paths", "MobileFaceNet", "#4f5ca7", "o"),
        ("paths_local", "DigiFace A0", "#13758d", "s"),
    ):
        ax.plot(
            range(1, 10),
            cosines(folder),
            label=label,
            color=color,
            lw=2.1,
            marker=marker,
            markersize=7,
            markeredgecolor="white",
        )
    ax.set(xlim=(0.65, 9.35), ylim=(0.63, 0.92), xticks=range(1, 10))
    ax.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    ax.set_ylabel("Mean same-person cosine", labelpad=10)
    ax.set_xlabel("Gap between view indices", labelpad=10)
    ax.grid(axis="y", color="#dbe2e9", lw=0.8)


def bridge(ax):
    summary = [r for r in rows("bridge/summary.csv") if r["model"] == "A0_frozen"]
    tar = {(r["roster"], r["method"]): 100 * float(r["tar"]) for r in summary}
    ax.set_title("B    Profile verification with DigiFace A0", loc="left", pad=39)
    y = range(5)
    for i, name in enumerate(LAYOUTS):
        ax.plot([tar[name, "h2_sym"], tar[name, "sym_a0"]], [i, i], lw=2.4, color="#bccad4")
    for key, label, color, marker, dx, align in (
        ("h2_sym", "Two hops", TEAL, "o", 8, "left"),
        ("sym_a0", "Three hops", BRICK, "D", -8, "right"),
    ):
        x = [tar[name, key] for name in LAYOUTS]
        ax.scatter(
            x,
            y,
            label=label,
            color=color,
            marker=marker,
            s=69,
            zorder=3,
            edgecolors="white",
            linewidths=0.8,
        )
        for xx, yy in zip(x, y, strict=True):
            ax.annotate(
                f"{xx:.2f}",
                (xx, yy),
                xytext=(dx, 0),
                textcoords="offset points",
                ha=align,
                va="center",
                color=color,
                weight="bold",
                fontsize=10,
            )
    ax.set(xlim=(79.5, 100.5), ylim=(4.5, -0.5), xticks=[80, 85, 90, 95, 100])
    ax.set_yticks(y, labels=LAYOUTS.values())
    ax.set_xlabel("True accept rate (%) at 1% target FAR", labelpad=10)
    ax.grid(axis="x", color="#dbe2e9", lw=0.8)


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
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 5.7), gridspec_kw={"width_ratios": [1, 1.17]})
    fig.subplots_adjust(left=0.081, right=0.976, bottom=0.245, top=0.71, wspace=0.62)
    fig.text(
        0.036,
        0.92,
        "FEI views show local continuity, with no gain from a third hop",
        size=17,
        weight="bold",
    )
    angles(axes[0])
    bridge(axes[1])
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, pad=7)
        ax.set_axisbelow(True)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.012),
            borderaxespad=0,
            frameon=False,
            ncol=2,
            handletextpad=0.5,
            columnspacing=1.6,
        )
    fig.text(
        0.037,
        0.073,
        "A    Mean across all view pairs at each ordinal gap for 200 people. The index encodes view order.",
        color=MUTED,
        size=10.2,
    )
    fig.text(
        0.037,
        0.028,
        "B    Symmetric scores on 400 genuine trials. Paired layouts give the reference indices for probes 1 and 10, respectively.",
        color=MUTED,
        size=10.2,
    )
    fig.savefig(ROOT / "angles.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
