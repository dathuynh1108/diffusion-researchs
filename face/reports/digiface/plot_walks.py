"""Rebuild the aggregate walk diagnostics graphic with Matplotlib."""

from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from plot import BLUE, GRID, INK, ROOT, SUB, TEAL, read


def chart():
    history = read("teacher_signal.csv")
    rows = [row for row in read("walk_probe.csv") if row["method"] == "A5v2"]
    epochs = [int(row["epoch"]) for row in history]
    excursions = [100 * float(r["return4"]) / (1 - float(r["leak4"])) for r in history]
    share = [100 * float(r["conditional_share"]) for r in history]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.labelcolor": SUB,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white")
    fig.subplots_adjust(left=0.074, right=0.967, top=0.715, bottom=0.20, wspace=0.40)
    fig.text(0.034, 0.92, "How the training signal changes", fontsize=20, weight="bold")
    fig.text(
        0.035,
        0.86,
        "DigiFace pilot   /   ArcFace with A5v2   /   3 seeds   /   16 identities × 8 images",
        fontsize=11,
        color=SUB,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    a.set_title("During training", loc="left", color=INK, size=13, weight="bold", pad=23)
    a.set_yscale("log")
    a.set_yticks([0.01, 0.1, 1, 10, 100])
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    a.set_xticks([3, 10, 20, 30, 40, 50, 60, 70, 77])
    a.tick_params(which="minor", length=0)
    a.set_xlim(3, 77)
    a.grid(axis="y", color=GRID)
    a.plot(epochs, excursions, color=BLUE, lw=2.5)
    a.plot(epochs, share, color=TEAL, lw=2.5)
    a.text(29, 15, "Left and returned¹", color=BLUE, weight="bold")
    a.text(12, 0.14, "Conditional loss share²", color=TEAL, weight="bold")
    a.set_xlabel("Scheduled epoch", labelpad=9)
    b.set_title("Frozen encoder at epoch 77", loc="left", color=INK, size=13, weight="bold", pad=23)
    methods = ["a1", "a2", "a3", "a5v2", "a7"]
    b.set_yticks(range(5), ["A1", "A2", "A3", "A5v2", "A7"])
    b.set_ylim(4.5, -0.7)
    b.set_xlim(0.216, 0.432)
    b.grid(axis="x", color=GRID)
    b.set_xticks([0.24, 0.28, 0.32, 0.36, 0.40])
    for j, m in enumerate(methods):
        values = [
            mean(float(r[m + "_margin"]) for r in rows if r["sampler"] == s)
            for s in ("random", "nearest")
        ]
        b.plot(values, [j, j], color="#bfcbd8", zorder=1, lw=2.5)
        for i, (v, name, color) in enumerate(
            zip(values, ("Random IDs", "Nearest class centers"), (BLUE, TEAL), strict=True)
        ):
            b.scatter(
                v,
                j,
                c=color,
                s=56,
                zorder=2,
                label=None if j else name,
                marker="o" if i == 0 else "D",
            )
            b.text(
                v + 0.006 * (2 * i - 1),
                j,
                f"{v:.3f}",
                ha="left" if i else "right",
                va="center",
                color=color,
                fontsize=9,
            )
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.098), ncol=2, fontsize=9)
    b.set_xlabel("Gradient cosine with the gallery margin loss³", labelpad=9)
    fig.text(
        0.035,
        0.071,
        "¹ Share of same-ID four-step endpoint mass that visited another ID.     ² Share of the auxiliary loss from the 10× conditional KL.",
        fontsize=9,
        color=SUB,
    )
    fig.text(
        0.035,
        0.030,
        "³ Matched focal images, disjoint training gallery. A higher cosine indicates closer local directions. It does not measure verification accuracy.",
        fontsize=9,
        color=SUB,
    )
    fig.savefig(ROOT / "walks.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    chart()
