"""Plot paired changes against the two WCCN baselines."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK = "#143449"
GREEN = "#007464"
BLUE = "#3A5C99"


def main():
    with (ROOT / "check/effects.csv").open(encoding="utf-8") as stream:
        data = {
            (r["source"], r["target"], r["method"]): r for r in csv.DictReader(stream)
        }
    panels = [
        ("muct", "muct", "MUCT → MUCT"),
        ("fei", "fei", "FEI → FEI"),
        ("muct", "pgu", "MUCT → Pgu-Face"),
        ("fei", "pgu", "FEI → Pgu-Face"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    fig.subplots_adjust(left=0.225, right=0.73, bottom=0.19, top=0.78)
    fig.text(
        0.035,
        0.914,
        "Hiệu chỉnh đầu đọc không gian so với WCCN",
        color=INK,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.035,
        0.85,
        "Chênh lệch log-TAR theo điểm phần trăm  ·  Trung bình 4 seed  ·  Khoảng bootstrap 95% theo người",
        color=INK,
        fontsize=10,
    )
    ax.axvline(0, color="#607585", lw=1.2)
    ax.axhline(3, color="#B6C6CD", lw=1)
    for i, (source, target, label) in enumerate(panels):
        y = 6 - 2 * i
        ax.text(
            -0.04,
            y,
            label,
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=INK,
            weight="bold",
            fontsize=11,
        )
        for key, color, shift in (("matched", GREEN, 0.32), ("affine", BLUE, -0.32)):
            r = data[source, target, "spatial_minus_" + key]
            value, lo, hi = [
                100 * float(r[k]) for k in ("log_tar", "log_tar_low", "log_tar_high")
            ]
            ax.errorbar(
                value,
                y + shift,
                xerr=[[value - lo], [hi - value]],
                fmt="o",
                ms=7,
                color=color,
                lw=2.2,
                capsize=4,
                label="WCCN sau L2" if key == "matched" else "WCCN trước L2",
            )
            text = f"{value:+.2f}   [{lo:+.2f} đến {hi:+.2f}]".replace(".", ",")
            ax.text(
                1.03,
                y + shift,
                text,
                ha="left",
                va="center",
                color=color,
                fontsize=10,
                transform=ax.get_yaxis_transform(),
            )
    ax.set(xlim=(-1.1, 4.05), ylim=(-0.9, 6.9), xticks=range(-1, 5), yticks=[])
    ax.tick_params(axis="x", colors=INK, length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2EBED")
    ax.spines[:].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles[:2],
        labels[:2],
        loc="lower left",
        bbox_to_anchor=(0.21, 0.016),
        frameon=False,
        ncol=2,
        labelcolor=INK,
    )
    fig.text(
        0.96,
        0.047,
        "Giá trị dương có lợi cho đầu đọc không gian",
        ha="right",
        color=INK,
        fontsize=9,
    )
    fig.savefig(ROOT / "effects.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
