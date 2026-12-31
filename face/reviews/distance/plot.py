"""Plot raw DigiFace verification rates from the two public coverage summaries."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent
POOLS = {"covered": 100, "three_quarters": 75, "half": 50, "quarter": 25, "external": 0}
INK = "#142c40"
SERIES = (
    ("cosine", "Direct cosine", INK, None, "--"),
    ("centroid", "Weighted centroid", "#007f77", "s", "-"),
    ("h3_a0", "Three-hop arrival", "#7971b4", "^", "-"),
    ("dd2_a0", "DD, t = 2", "#d47109", "o", "-"),
    ("dd32_a0", "DD, t = 32", "#b52448", "D", "-"),
)


def read(folder):
    with (ROOT / folder / "summary.csv").open(encoding="utf-8", newline="") as source:
        return {
            (r["method"], POOLS[r["pool"]]): (100 * float(r["tar"]), 100 * float(r["far"]))
            for r in csv.DictReader(source)
            if r["pool"] in POOLS
        }


def plot():
    grid, horizon = read("grid"), read("horizon")
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.1))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.225, top=0.735, wspace=0.23)
    fig.text(
        0.044, 0.928, "DigiFace verification as gallery coverage falls", weight="bold", size=18
    )
    fig.text(
        0.045,
        0.875,
        "Each method retains its threshold calibrated at 0.1% FAR with full coverage. "
        "All scores are ungated.",
        color="#42586b",
        size=11.5,
    )
    axes[0].set_ylim(-3, 106)
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.027, 165)
    axes[1].yaxis.set_minor_locator(NullLocator())
    for j, (ax, title, ticks) in enumerate(
        zip(
            axes,
            ("A    True accept rate", "B    False accept rate   ·   log scale"),
            ([0, 20, 40, 60, 80, 100], [0.05, 0.1, 0.5, 1, 5, 10, 50, 100]),
            strict=True,
        )
    ):
        ax.set_title(title, loc="left", fontsize=13, color=INK, weight="bold", pad=11)
        ax.set_yticks(ticks, [f"{v:g}%" for v in ticks])
        ax.set_xlim(104, -4)
        ax.set_xticks(list(POOLS.values()), [f"{x}%" for x in POOLS.values()])
        ax.tick_params(colors="#42586b", length=0, pad=7)
        ax.set_xlabel("Endpoint identities represented in the gallery", labelpad=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ea", linewidth=0.85)
        for key, label, color, marker, style in SERIES:
            data = horizon if key == "dd32_a0" else grid
            xs = [100, 50, 0] if key == "dd32_a0" else list(POOLS.values())
            ys = [data[key, x][j] for x in xs]
            ax.plot(
                xs,
                ys,
                color=color,
                linestyle=style,
                linewidth=2.1,
                label=label,
                marker=marker,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.9,
            )
        for key, offset in (("dd32_a0", (0, 9)), ("dd2_a0", (0, -20))):
            y = (horizon if key == "dd32_a0" else grid)[key, 50][j]
            ax.annotate(
                f"{y:.2f}%",
                (50, y),
                xytext=offset,
                textcoords="offset points",
                color={s[0]: s[2] for s in SERIES}[key],
                weight="bold",
                ha="center",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=len(SERIES),
        loc="center",
        bbox_to_anchor=(0.5, 0.824),
        frameon=False,
        columnspacing=1.8,
    )
    fig.text(
        0.045,
        0.062,
        "DD denotes full-state diffusion distance. All graph scores use α = 0. "
        "Time 32 was measured at 100%, 50% and 0% coverage.",
        size=10.3,
        color="#42586b",
    )
    fig.savefig(ROOT / "coverage.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
