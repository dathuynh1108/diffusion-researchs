"""Regenerate the composition figure from aggregate CSVs only."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
INK = "#132F47"
MUTED = "#456073"
TEAL = "#006C69"
RUST = "#AC421C"


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(x):
    return f"{x:+.3f}".replace(".", ",").replace("-", "−")


def axes_format(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=14)
    ax.tick_params(colors=MUTED, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E8EE")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def plot():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.65), width_ratios=[1, 1, 0.85])
    fig.subplots_adjust(left=0.062, right=0.98, bottom=0.235, top=0.685, wspace=0.32)
    fig.text(
        0.024,
        0.91,
        "Khi nào đồ thị cải thiện xác minh so với WCCN?",
        color=INK,
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.025,
        0.83,
        "TAR tại ngưỡng hiệu chỉnh FMR 0,1%    /    Chênh lệch tính bằng điểm phần trăm    /    A0, 4 seed",
        color=MUTED,
        fontsize=11,
    )
    for ax, part in ((a, 4), (b, 5)):
        axes_format(ax, f"DigiFace  ·  Phần {part}")
        effects = {
            r["stratum"]: r
            for r in rows(f"part{part}/contrasts.csv")
            if r["split"] == "test" and r["metric"] == "tar" and r["right"] == "wccn"
        }
        y, low, high = (
            [100 * float(effects[k][column]) for k in ("same", "cross")]
            for column in ("delta", "sim_lo", "sim_hi")
        )
        ax.fill_between([0, 100], low, high, color=TEAL, alpha=0.14, lw=0)
        ax.plot([0, 100], y, lw=2.5, color=TEAL, marker="o")
        ax.axhline(0, color="#667C8B", lw=1)
        ax.set(
            xticks=[0, 25, 50, 75, 100],
            xlim=(-4, 104),
            ylim=(-0.5, 0.92),
            yticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8],
        )
        ax.set_xlabel("Tỷ lệ cặp thật khác khối (%)", color=INK, labelpad=9)
        ax.text(
            2,
            low[0] - 0.04,
            number(y[0]),
            fontsize=10,
            color=TEAL,
            va="top",
            weight="bold",
        )
        ax.text(
            98,
            high[1] + 0.035,
            number(y[1]),
            fontsize=10,
            color=TEAL,
            ha="right",
            weight="bold",
        )
    axes_format(c, "MUCT  ·  Ảnh thật")
    effects = {
        r["stratum"]: r
        for r in rows("a0/contrasts.csv")
        if r["metric"] == "tar" and r["right"] == "wccn"
    }
    for i, k in enumerate(("same", "cross")):
        y, lo, hi = [
            100 * float(effects[k][col]) for col in ("delta", "sim_lo", "sim_hi")
        ]
        c.errorbar(i, y, [[y - lo], [hi - y]], fmt="o", color=RUST, lw=2.5, capsize=6)
        c.text(
            i,
            lo - 0.07,
            number(y),
            color=RUST,
            ha="center",
            va="top",
            weight="bold",
            fontsize=10,
        )
    c.axhline(0, color="#667C8B", lw=1)
    c.set(
        ylim=(-2.15, 0.45),
        xlim=(-0.5, 1.5),
        xticks=[0, 1],
        xticklabels=["Cùng camera", "Khác camera"],
        yticks=[-2, -1.5, -1, -0.5, 0],
    )
    c.set_xlabel("Cả hai nhóm đổi ánh sáng", color=INK, labelpad=9)
    fig.text(
        0.025,
        0.037,
        "Dải đồng thời 95% trong từng tập. Thang tung của MUCT khác DigiFace. Khối số tệp của DigiFace chưa có nhãn camera.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "composition.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    plot()
