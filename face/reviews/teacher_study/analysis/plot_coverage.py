"""Rebuild the verification figure from published aggregate counts only."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    with (ROOT / "results" / "gallery" / file).open() as f:
        return list(csv.DictReader(f))


def main():
    delta = read("paired.csv")
    rates = read("agreement.csv")
    colors = ["#14666A", "#C75A24"]
    ink = "#192e47"
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(13.4, 5.9))
    fig.subplots_adjust(left=0.063, right=0.98, bottom=0.19, top=0.73, wspace=0.3)
    fig.text(
        0.04,
        0.905,
        "Mức giảm nhận nhầm lớn nhất khi kho phủ gần một nửa số người",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.04,
        0.834,
        "CFP   /   Mục tiêu FMR 0,1%   /   Ngưỡng cố định từ tập hiệu chỉnh   /   98.592 lượt khác người mỗi cấu hình",
        fontsize=11.5,
    )
    for a in ax:
        a.tick_params(length=0, pad=7)
    for i, enc in enumerate(["cnn", "vit"]):
        points = []
        for case in ["external", "quarter", "pooled_halves", "remaining", "full"]:
            (row,) = [
                r
                for r in delta
                if r["encoder"] == enc
                and r["denom"] == "1000"
                and r["coverage"] == case
                and r["baseline"] == "cosine"
            ]
            points.append(float(row["fa_mean"]))
        ax[0].plot(np.arange(5), points, "o-", c=colors[i], lw=2.4, ms=8, clip_on=False)
        for j, p in enumerate(points):
            ax[0].annotate(
                f"{p:+.2f}".rstrip("0").rstrip(".").replace(".", ","),
                (j, p),
                xytext=(0, 10 if (i == 1) != (j == 4) else -17),
                textcoords="offset points",
                ha="center",
                color=colors[i],
                weight="bold",
                fontsize=10,
            )
    ax[0].axhline(0, color=ink, lw=0.8, alpha=0.5, zorder=-2)
    ax[0].set(
        ylim=(-66, 19),
        yticks=[-60, -40, -20, 0],
        xticks=range(5),
        xticklabels=["0%", "25%", "50%", "75%", "100%"],
    )
    ax[0].yaxis.grid(True, color="#e4ebf2", zorder=-3)
    ax[0].set_title(
        "Chênh lệch số nhận nhầm so với cosine",
        loc="left",
        pad=13,
        fontsize=13,
        weight="bold",
    )
    ax[0].legend(
        handles=[
            Line2D([], [], color=c, marker="o", label=l)
            for c, l in zip(colors, ("CNN", "ViT"), strict=True)
        ],
        loc="lower left",
        ncol=2,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0, -0.32),
    )
    ax[0].set_xlabel("Tỷ lệ người có ảnh trong kho", labelpad=10)
    palette = ["#bacbde", "#923d67", "#537396"]
    for y, (enc, method) in enumerate(
        [
            ("vit", "cross_second"),
            ("vit", "cosine"),
            ("cnn", "cross_second"),
            ("cnn", "cosine"),
        ]
    ):
        a = [
            r
            for r in rates
            if r["coverage"] in ("half", "complement")
            and r["encoder"] == enc
            and r["method"] == method
            and r["rule"] == "worst_cal"
            and r["denom"] == "1000"
        ]
        assert len(a) == 20
        x = 0.0
        for n, c in enumerate(palette):
            value = mean(int(r["fa_cov" + str(n)]) for r in a)
            ax[1].barh(y, value, left=x, color=c, height=0.52)
            if n == 1:
                ax[1].text(
                    x + value / 2,
                    y + 0.38,
                    f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ","),
                    ha="center",
                    va="center",
                    color=c,
                    weight="bold",
                )
            x += value
        ax[1].text(
            x + 2,
            y,
            f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ","),
            va="center",
            weight="bold",
        )
    ax[1].set(
        yticks=range(4),
        yticklabels=[
            "ViT · Có xét kho",
            "ViT · Cosine",
            "CNN · Có xét kho",
            "CNN · Cosine",
        ],
        xlim=(0, 145),
        ylim=(-0.5, 3.75),
        xticks=[],
    )
    ax[1].set_title(
        "Số nhận nhầm khi kho phủ gần 50%",
        loc="left",
        pad=13,
        fontsize=13,
        weight="bold",
    )
    ax[1].axhline(1.58, color="#dae3ed", lw=1)
    ax[1].legend(
        handles=[
            Patch(facecolor=c, label=l)
            for c, l in zip(palette, ("Không ai", "Một người", "Cả hai"), strict=True)
        ],
        loc="lower left",
        ncol=3,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(-0.09, -0.32),
        title="Người thực sự có trong kho",
        title_fontsize=10,
    )
    fig.savefig(ROOT / "coverage.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
