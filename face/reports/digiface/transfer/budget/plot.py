"""Paired effects on the three target datasets with two training budgets."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
PANELS = (("muct", "MUCT", 68), ("fei", "FEI", 49), ("pgu", "Pgu-Face", 50))
INK = "#193649"


def load(path):
    with path.open() as stream:
        return {(r["panel"], r["method"]): r for r in csv.DictReader(stream)}


def main():
    low = load(ROOT / "low/effects.csv")
    full = {}
    for dataset, _, _ in PANELS:
        full.update(load(ROOT / f"check/{dataset}/effects.csv"))
    groups = [
        (full, "output", "Hồi quy trên 512 chiều", "#007666"),
        (full, "pool", "Trung bình kênh", "#007666"),
        (full, "long", "Fine-tune mở rộng", "#007666"),
        (low, "output", "Hồi quy trên 512 chiều", "#355C96"),
        (low, "pool", "Trung bình kênh", "#355C96"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 5.1), sharey=True)
    fig.subplots_adjust(left=0.227, right=0.983, top=0.720, bottom=0.218, wspace=0.115)
    fig.text(
        0.032,
        0.909,
        "Hiệu log-TAR khi thích nghi lớp chiếu cuối",
        size=17,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.032,
        0.843,
        "Spatial trừ từng đối chứng (điểm phần trăm)  ·  Phía phải vạch 0 có lợi cho spatial",
        size=11,
        color=INK,
    )
    ys = [0, 1, 2, 3.8, 4.8]
    for ax, (panel, title, n) in zip(axes, PANELS, strict=True):
        ax.set_title(
            f"{title}  ·  {n} người học", fontsize=12, pad=13, color=INK, weight="bold"
        )
        ax.set_xlim(-3.8, 3.8)
        ax.set_ylim(5.34, -0.65)
        ax.grid(axis="x", lw=0.6, color="#E3E9ED")
        ax.axvline(0, lw=1, color=INK)
        ax.set_yticks(ys, [g[2] for g in groups])
        ax.set_xticks(
            [-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "+1", "+2", "+3"]
        )
        ax.tick_params(length=0, labelcolor=INK, pad=7)
        ax.spines[:].set_visible(False)
        ax.axhspan(-0.63, 2.61, color="#F1F7F5", zorder=-2)
        ax.axhspan(3.22, 5.32, color="#F2F6FB", zorder=-2)
        for y, (table, other, _, color) in zip(ys, groups, strict=True):
            r = table[panel, "spatial_minus_" + other]
            value, lo, hi = (
                100 * float(r[k]) for k in ("log_tar", "log_tar_low", "log_tar_high")
            )
            ax.plot([lo, hi], [y, y], lw=2.3, color=color, solid_capstyle="round")
            ax.scatter(
                value, y, color=color, zorder=3, s=48, edgecolor="white", linewidth=0.8
            )
    fig.text(0.031, 0.705, "ĐỦ TẬP HỌC", size=10, weight="bold", color=groups[0][-1])
    fig.text(0.031, 0.414, "16 NGƯỜI HỌC", size=10, weight="bold", color=groups[-1][-1])
    fig.text(
        0.032,
        0.088,
        "Trung bình bốn seed. Thanh ngang là khoảng 95% ghép theo người kiểm tra. Nhóm 16 người dùng tám tập con.",
        size=10,
        color=INK,
    )
    fig.text(
        0.032,
        0.035,
        "Hàng trên chọn tham số bằng validation. Hàng dưới dùng cùng bộ tham số cố định trên cả ba miền.",
        size=10,
        color=INK,
    )
    fig.savefig(ROOT / "effects.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
