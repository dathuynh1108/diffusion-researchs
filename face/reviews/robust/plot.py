"""Plot shifts in acceptance by enrollment similarity using only aggregate counts."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parent
INK = "#152f45"
MUTED = "#465f71"
KEY = [("mean", "Mean", "#57708b"), ("spread", "Spread", "#00796b"), ("full", "Full", "#b3481c")]


def plot():
    with (ROOT / "audit/risk.csv").open(encoding="utf-8", newline="") as f:
        rows = {
            (r["method"], int(r["quintile"])): r for r in csv.DictReader(f) if r["rule"] == "roc"
        }
    groups = range(1, 6)
    probes = sum(int(rows["mean", i]["queries"]) for i in groups)
    fas = sum(int(rows["mean", i]["fa"]) for i in groups)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.715, bottom=0.226, wspace=0.22)
    fig.text(
        0.045,
        0.901,
        "Where the two-photo score changes decisions",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.832,
        f"MS1MV2 audit    /    MobileFaceNet    /    {probes:,} probes    /    {fas:,} false accepts per method",
        fontsize=11,
        color=MUTED,
    )
    for ax, title, field in zip(
        axes,
        ("Genuine probes rejected", "Impostor comparisons accepted"),
        ("miss", "fa"),
        strict=True,
    ):
        ax.set_title(title, fontsize=12, color=INK, loc="left", pad=13, weight="bold")
        for j, (k, label, color) in enumerate(KEY):
            records = [rows[k, i] for i in groups]
            y = [
                int(r["queries"]) - int(r["correct"]) if field == "miss" else int(r[field])
                for r in records
            ]
            ax.bar(np.arange(5) + 0.26 * (j - 1), y, width=0.235, label=label, color=color)
        ax.set_xticks(range(5), ["Least similar", "2", "3", "4", "Most similar"])
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#dce4ea", linewidth=0.85)
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(length=0, pad=6, labelcolor=MUTED, labelsize=9.3)
    axes[0].legend(
        ncol=3,
        loc="upper right",
        frameon=False,
        fontsize=9.6,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.2,
        labelcolor=INK,
    )
    fig.text(
        0.045,
        0.095,
        "Each group contains one fifth of the templates, ordered by cosine between the two enrollment photos.",
        fontsize=10.4,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.041,
        "Each method uses one global threshold. False accepts can shift between groups while their total stays fixed.",
        fontsize=10.4,
        color=MUTED,
    )
    fig.savefig(ROOT / "risk.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
