"""Paired differences between the locked margin and its controls."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
PANELS = (
    ("balanced", "Phần 4  ·  8 ảnh", "#486993"),
    ("part5", "Phần 5  ·  8 ảnh", "#486993"),
    ("margin", "Nhóm mới  ·  5 ảnh", "#006B5D"),
)
CONTROLS = {
    "fixed": "Biên cố định 0,5",
    "high": "Biên cố định 0,6",
    "direct": "Cosine trực tiếp",
    "reverse_direct": "Đảo dấu cosine",
    "reverse_degree": "Đảo dấu bậc",
    "shuffle": "Tráo trong hàng",
    "conditional": "Tráo trong nhóm",
    "graph": "Graph512",
    "both": "Loss cặp khó",
}
INK = "#193649"


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.65), sharey=True)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.75, bottom=0.19, wspace=0.14)
    fig.text(
        0.035,
        0.912,
        "Biên hai bước đảo dấu so với từng đối chứng",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.853,
        "Hiệu log-TAR (điểm phần trăm)  ·  Phía phải vạch 0 có lợi cho biên hai bước đảo dấu",
        color=INK,
        fontsize=11,
    )
    for ax, (panel, title, color) in zip(axes, PANELS, strict=True):
        with (ROOT / "check" / panel / "effects.csv").open() as stream:
            rows = {r["method"]: r for r in csv.DictReader(stream)}
        ax.set_title(title, fontsize=12, color=color, weight="bold", pad=11)
        ax.set_xlim(-0.13, 0.23)
        ax.set_ylim(len(CONTROLS) - 0.45, -0.55)
        ax.set_yticks(range(len(CONTROLS)), CONTROLS.values())
        ax.set_xticks([-0.1, 0, 0.1, 0.2], ["−0,1", "0", "+0,1", "+0,2"])
        ax.tick_params(length=0, labelcolor=INK, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", lw=0.6, color="#DBE3E8")
        ax.set_axisbelow(True)
        ax.axvline(0, color=INK, lw=1)
        for i, key in enumerate(CONTROLS):
            if not i % 2:
                ax.axhspan(i - 0.48, i + 0.48, color="#F2F6F8", zorder=-2)
            point, low, high = (
                100 * float(rows[key][c]) for c in ("delta", "lo", "hi")
            )
            ax.plot([low, high], [i, i], color=color, lw=2, solid_capstyle="round")
            ax.scatter(
                point, i, s=42, color=color, edgecolor="white", linewidth=0.8, zorder=3
            )
    fig.text(
        0.035,
        0.048,
        "Trung bình 4 seed. Thanh ngang biểu diễn khoảng 95% từ 1.000 lượt bootstrap ghép theo người kiểm tra.",
        fontsize=10,
        color=INK,
    )
    fig.savefig(ROOT / "effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
