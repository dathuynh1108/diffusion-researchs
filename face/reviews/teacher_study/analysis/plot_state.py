"""Rebuild state.png solely from the published LFW transfer counts."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "cosine": "Cosine",
    "cross": "Điểm chéo",
    "binary_bounded": "Trạng thái nhị phân",
    "diffuse_bounded": "Có khuếch tán",
    "degree_bounded": "Chỉ chuẩn hóa bậc",
}
INK, MUTED, RULE = "#192e47", "#50667f", "#d7e1ec"
COLORS = ("#bacbde", "#923d67", "#537396")
HALF = 305
ROUNDS = 6 * 2  # C(4, 2) pairs of image slots, two complementary galleries.
BOTH = HALF * (HALF - 1) * ROUNDS
EXPOSURES = (BOTH, 2 * HALF**2 * ROUNDS, BOTH)


def number(value):
    return f"{value:,}".replace(",", ".")


def read(encoder):
    path = ROOT / "results" / "state" / f"transfer_{encoder}.csv"
    groups = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["coverage"], row["shots"], row["denom"], row["rule"]) != (
                "half",
                "2",
                "1000",
                "fixed",
            ):
                continue
            method = row["method"]
            if method not in METHODS:
                continue
            if row["encoder"] != encoder or method in groups:
                raise ValueError("Expected a single row per encoder and method")
            counts = tuple(int(row[f"fa{i}"]) for i in range(3))
            if sum(counts) != int(row["fa"]) or int(row["impostors"]) != sum(EXPOSURES):
                raise ValueError(
                    "False match counts disagree with the half-gallery design"
                )
            if int(row["genuine"]) != 2 * HALF * ROUNDS or int(row["tp"]) != 7308:
                raise ValueError("Update the figure for changed genuine counts")
            groups[method] = counts
    if groups.keys() != METHODS.keys():
        raise ValueError("Incomplete transfer comparison")
    return groups


def main():
    results = {label: read(label.lower()) for label in ("CNN", "ViT")}
    fig, ax = plt.subplots(figsize=(14.8, 8.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def label(x, y, text, size=12, bold=False, color=INK, align="left"):
        ax.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            va="center",
            ha=align,
            fontfamily="DejaVu Sans",
            weight="bold" if bold else "normal",
        )

    label(0.035, 0.933, "Số lượt nhận nhầm theo mức hiện diện trong kho", 21, True)
    label(
        0.035,
        0.868,
        "LFW   /   305 trong 610 người có 2 ảnh tham chiếu   /   "
        "Ngưỡng riêng cố định từ CFP   /   FMR mục tiêu 0,1%",
        12,
        color=MUTED,
    )
    left, columns = 0.283, (0.735, 0.833, 0.931)
    label(0.035, 0.775, "Mô hình", 11.5, True)
    label(0.121, 0.775, "Cách chấm", 11.5, True)
    label(left, 0.798, "Tổng số nhận nhầm", 12, True)
    label(
        left, 0.755, f"trên {number(sum(EXPOSURES))} lượt khác người", 10.5, color=MUTED
    )
    for x, caption, count, color in zip(
        columns, ("Không ai", "Một người", "Cả hai"), EXPOSURES, COLORS, strict=True
    ):
        ax.plot(x - 0.039, 0.798, marker="s", markersize=9, color=color)
        label(x + 0.008, 0.798, caption, 11.5, True, align="center")
        label(x, 0.755, f"{number(count)} lượt", 10, color=MUTED, align="center")

    ax.hlines((0.718, 0.438, 0.158), 0.035, 0.965, color=RULE, lw=1)
    scale = 0.339 / max(sum(c) for panel in results.values() for c in panel.values())
    for i, (encoder, panel) in enumerate(results.items()):
        center = 0.578 - i * 0.28
        label(0.035, center, encoder, 14, True)
        for j, (method, name) in enumerate(METHODS.items()):
            y = center + (2 - j) * 0.052
            label(0.121, y, name, 11.6)
            start = left
            for x, count, color in zip(columns, panel[method], COLORS, strict=True):
                width = count * scale
                ax.barh(
                    y, width, height=0.031, left=start, color=color, edgecolor="none"
                )
                label(x, y, number(count), 11.5, align="center")
                start += width
            label(start + 0.007, y, number(sum(panel[method])), 11.5, True)

    label(
        0.035,
        0.102,
        "Cả năm cách chấm đều nhận đúng 7.308 / 7.320 lượt cùng người (99,84%) trên mỗi bộ mã hóa.",
        12.4,
        True,
    )
    label(
        0.035,
        0.049,
        "Mỗi người có 6 cặp ảnh, mỗi cặp được thử trên hai kho bù nhau. Ba nhóm đếm số người trong cặp có ảnh trong kho.",
        11,
        color=MUTED,
    )
    fig.savefig(ROOT / "state.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
