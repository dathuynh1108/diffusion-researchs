"""Optional report graphic. Requires matplotlib. Rebuild with python plot.py."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parent
INK, TEAL, BLUE, SUB, GRID = "#162e46", "#007a69", "#4264a6", "#496279", "#dfe7ec"


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chart():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.labelcolor": SUB,
        }
    )
    rows = read("teacher_signal.csv")
    metrics = read("geometry_metrics.csv")
    fig = plt.figure(figsize=(13.4, 5.7), facecolor="white")
    fig.text(
        0.045,
        0.917,
        "DIGIFACE    /    A5v2 HARD TEACHER      •      3 TRAINING SEEDS",
        color=TEAL,
        fontsize=10,
        weight="bold",
    )
    fig.text(
        0.045,
        0.828,
        "How much does the teacher add beyond same-identity mass?",
        fontsize=19,
        weight="bold",
    )
    fig.text(0.045, 0.743, "Geometry share of auxiliary loss", fontsize=14, weight="bold")
    fig.text(
        0.045,
        0.69,
        "Training logs  •  conditional KL weighted by 10  •  log scale",
        color=SUB,
    )
    fig.text(
        0.56,
        0.743,
        "Walks ending outside the original identity",
        fontsize=13.5,
        weight="bold",
    )
    fig.text(
        0.56,
        0.69,
        "Frozen epoch 77  •  separate train and development panels",
        color=SUB,
    )
    left = fig.add_axes([0.106, 0.236, 0.366, 0.386])
    right = fig.add_axes([0.64, 0.236, 0.257, 0.386])
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=7)
        ax.set_axisbelow(True)
    left.grid(axis="y", color=GRID)
    left.set_yscale("log")
    left.set_ylim(0.002, 110)
    left.set_xlim(2, 81)
    left.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    left.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    left.minorticks_off()
    left.set_xticks([3, 10, 20, 30, 40, 50, 60, 70, 77])
    left.set_xlabel("Epoch", labelpad=5)
    x = [int(r["epoch"]) for r in rows]
    y = [float(r["conditional_share"]) * 100 for r in rows]
    left.plot(x, y, color=TEAL, linewidth=2.6)
    for e, dx, dy, digits in [(3, 8, -4, 1), (30, 7, 7, 2), (77, -4, 9, 4)]:
        v = y[x.index(e)]
        left.scatter(e, v, c=TEAL, s=49, zorder=4)
        left.annotate(
            f"{v:.{digits}f}%",
            (e, v),
            xytext=(dx, dy),
            textcoords="offset points",
            color=TEAL,
            weight="bold",
            ha="right" if dx < 0 else "left",
        )
    right.grid(axis="x", color=GRID)
    right.set_xlim(0, 55)
    right.set_ylim(-0.65, 3.65)
    right.set_xticks([0, 10, 20, 30, 40, 50], labels=[f"{v}%" for v in range(0, 51, 10)])
    right.set_yticks([0, 1, 2, 3], labels=["4 steps", "", "1 step", ""])
    for label in right.get_yticklabels():
        label.set_fontweight("bold")
    for i, k in enumerate(("leak4_eps0.25", "stay1_mean_eps0.25")):
        for j, (split, title, color) in enumerate([("val", "Dev", BLUE), ("train", "Train", TEAL)]):
            data = [float(r[k]) for r in metrics if r["method"] == "A5v2" and r["split"] == split]
            assert len(data) == 3
            value = 100 * (1 - mean(data) if i else mean(data))
            row = 2 * i + j * 0.69
            right.barh(row, value, height=0.47, color=color)
            right.text(
                value + 1,
                row,
                f"{title}  {value:.1f}%",
                va="center",
                color=color,
                weight="bold",
                fontsize=10,
            )
    fig.text(
        0.045,
        0.086,
        "The left plot uses a ratio of seed means before the outer loss weight. Each split on the right uses 18 fixed batches of 16 identities × 8 images.",
        fontsize=10,
        color=SUB,
    )
    fig.text(
        0.045,
        0.04,
        "These diagnostics describe the original fixed-weight runs. A scheduled reduction in the graph weight still requires a controlled trial.",
        fontsize=10,
        color=SUB,
    )
    fig.savefig(ROOT / "teacher_signal.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    chart()
