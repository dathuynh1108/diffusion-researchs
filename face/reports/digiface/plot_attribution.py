"""Plot the exploratory 30-epoch contrasts and their joint uncertainty."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, SUB, BLUE, GREEN = "#142c40", "#435c70", "#335e9e", "#007063"


def main():
    with (ROOT / "attribution_short.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if float(r["target_far"]) == 0.001]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "xtick.color": SUB,
            "ytick.color": SUB,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.9))
    fig.subplots_adjust(left=0.10, right=0.912, top=0.73, bottom=0.245, wspace=0.43)
    fig.text(0.03, 0.91, "What does diffusion add at epoch 30?", fontsize=19, weight="bold")
    fig.text(
        0.031,
        0.846,
        "DigiFace   /   Change in TAR at a calibration FAR of 0.1%   /   Percentage points   /   Three paired seeds",
        fontsize=11,
        color=SUB,
    )
    for ax, baseline, title in [
        (a, True, "Compared with ArcFace"),
        (b, False, "Compared with another auxiliary loss"),
    ]:
        data = [r for r in rows if (r["control"] == "A0") == baseline]
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_xlim(-0.75, 0.9)
        ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6, 0.9])
        ax.grid(axis="x", color="#e3eaf0")
        ax.axvline(0, color="#637689", lw=1)
        ax.set_axisbelow(True)
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.set_yticks(range(len(data)), [f"{r['method']} − {r['control']}" for r in data])
        ax.set_title(title, fontweight="bold", color=INK, loc="left", pad=13, fontsize=12)
        for i, row in enumerate(data):

            def pp(key, r=row):
                return 100 * float(r[key])

            l, h = (pp("delta_tar_simultaneous95_" + k) for k in ("low", "high"))
            color = GREEN if l > 0 else BLUE
            value = pp("delta_tar")
            ax.plot([l, h], [i, i], lw=1.6, color=color)
            ax.plot(
                [pp("delta_tar_ci95_low"), pp("delta_tar_ci95_high")],
                [i, i],
                lw=5,
                color=color,
                solid_capstyle="butt",
            )
            ax.scatter(
                [value], [i], marker="o", facecolor="white", edgecolor=color, zorder=3, lw=2, s=48
            )
            ax.text(
                0.983, i, f"{value:+.3f}", color=color, va="center", fontsize=9.5, weight="bold"
            )
    fig.text(
        0.03,
        0.132,
        "Circles show mean changes. Thick lines show pointwise 95% intervals. Thin lines show simultaneous 95% bands across the 12 contrasts.",
        fontsize=10,
        color=SUB,
    )
    fig.text(
        0.03,
        0.071,
        "Exploratory reanalysis of the same 500 calibration and 500 test identities. Intervals resample identities and keep the training seeds fixed.",
        fontsize=10,
        color=SUB,
    )
    fig.savefig(ROOT / "attribution.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
