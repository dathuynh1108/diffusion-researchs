"""Plot the locked contrasts for both protocols from aggregate CSVs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
GROUPS = (
    (
        "Huấn luyện từ epoch 3",
        (("Move", "A0"), ("Move", "Cut"), ("Move", "U"), ("A5v2", "A0")),
    ),
    ("Sau 30 epoch chung", (("A5v2", "A3"), ("A3", "A0"), ("A5v2", "A0"))),
)
PANELS = (
    ("main", "Phần 4   ·   10 ảnh/người", "#116b68"),
    ("five", "Nhóm mới   ·   5 ảnh/người", "#5b4f93"),
)
INK = "#172e46"
MUTED = "#4e6172"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["metric"] == "tar_1000" and r["seed"] == "mean"
        ]
    return {
        (r["method"], r["control"]): np.array(
            [float(r[k]) * 100 for k in ("ci95_low", "delta", "ci95_high")]
        )
        for r in rows
    }


def number(x):
    return f"{x:+.3f}".replace(".", ",").replace("-", "−")


def figure(root):
    data = [
        [read(root / name / folder / "contrasts.csv") for name, _, _ in PANELS]
        for folder in ("", "late")
    ]
    limit = max(
        abs(x).max() for group in data for panel in group for x in panel.values()
    )
    limit = max(0.5, np.ceil(limit * 10 + 1) / 10)
    fig = Figure(figsize=(12, 7.6), facecolor="white")
    fig.text(
        0.04,
        0.94,
        "Đổi đích giám sát làm TAR thay đổi bao nhiêu?",
        color=INK,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.04,
        0.895,
        "Chênh lệch theo điểm phần trăm   /   Ngưỡng riêng từ tập hiệu chỉnh tại FMR mục tiêu 0,1%   /   Epoch 77",
        fontsize=11.5,
        color=MUTED,
    )
    heights = [0.36, 0.27]
    for column, (_, title, color) in enumerate(PANELS):
        x = 0.255 + 0.38 * column
        fig.text(x, 0.825, title, fontsize=13, weight="bold", color=color)
        for group, (heading, pairs) in enumerate(GROUPS):
            y = [0.445, 0.125][group]
            if column == 0:
                fig.text(
                    0.04,
                    y + heights[group] - 0.014,
                    heading,
                    fontsize=11.7,
                    color=INK,
                    weight="bold",
                )
            ax = fig.add_axes([x, y, 0.265, heights[group]])
            ax.axvspan(-0.30, 0.30, color="#eaf0f5")
            ax.axvline(0, color="#889aa9", lw=1.1)
            ax.set(xlim=(-limit, limit), ylim=(-0.5, len(pairs) - 0.5), yticks=[])
            ax.spines[:].set_visible(False)
            for i, pair in enumerate(pairs):
                low, point, high = data[group][column][pair]
                row = len(pairs) - 1 - i
                ax.plot(
                    [low, high], [row, row], color=color, lw=2, solid_capstyle="round"
                )
                ax.scatter(
                    point,
                    row,
                    color=color,
                    edgecolor="white",
                    linewidth=0.8,
                    s=75,
                    zorder=5,
                )
                if column == 0:
                    label = " − ".join(pair).replace(
                        "A0", "tắt" if group else "ArcFace"
                    )
                    ax.text(
                        -0.81,
                        row,
                        label,
                        transform=ax.get_yaxis_transform(),
                        color=INK,
                        fontsize=12,
                        va="center",
                    )
                ax.text(
                    1.045,
                    row,
                    number(point),
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    fontsize=12,
                    va="center",
                    weight="bold",
                )
            ax.set_xticks([-limit, -0.3, 0, 0.3, limit])
            ax.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda t, _: (
                        f"{t:.1f}".replace(".", ",").replace("-", "−") if t else "0"
                    )
                )
            )
            ax.tick_params(
                axis="x",
                length=0,
                pad=4,
                colors=MUTED,
                labelsize=10,
                labelbottom=bool(group),
            )
    fig.text(
        0.04,
        0.048,
        "Điểm là trung bình bốn seed. Đoạn thẳng là khoảng 95% ghép theo người. Vùng nền đánh dấu biên ±0,30 điểm.",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.014,
        "Ở nhóm dưới, cả ba nhánh học A5v2 đến hết epoch 30. Nhánh tắt chỉ giữ ArcFace từ epoch 31.",
        fontsize=11,
        color=MUTED,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    figure(root).savefig(root / "contrasts.png", dpi=160)
