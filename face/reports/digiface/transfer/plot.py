"""Plot observed paired improvements in percentage points."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NAVY = "#17354D"
TEAL = "#00766B"
ORANGE = "#A04B21"


def interval(file, **filters):
    with (ROOT / file).open(encoding="utf-8") as stream:
        (row,) = (
            r
            for r in csv.DictReader(stream)
            if all(r[k] == v for k, v in filters.items())
        )
    return [float(row[k]) * 100 for k in ("log_tar", "log_tar_low", "log_tar_high")]


def main():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.326, right=0.725, top=0.81, bottom=0.14)
    rows = [
        (
            "MUCT · hai bộ ánh sáng",
            "muct/effects.csv",
            {"group": "main", "other": "matched"},
        ),
        (
            "FEI · hai nửa chuỗi xoay",
            "fei/effects.csv",
            {"group": "main", "other": "matched"},
        ),
        (
            "MUCT · giữ lại từng camera",
            "muct/effects.csv",
            {"group": "held", "other": "matched"},
        ),
        (
            "FEI · giữ lại hai góc ngoài",
            "fei/effects.csv",
            {"group": "held", "other": "matched"},
        ),
        ("MUCT · bộ ánh sáng thứ ba", "middle/effects.csv", {"group": "all"}),
        ("FEI · ảnh 11–12", "extra/effects.csv", {"captures": "11-12"}),
        ("FEI · ảnh 13–14", "extra/effects.csv", {"captures": "13-14"}),
    ]
    ax.set_xlim(-5.5, 6.5)
    ax.set_ylim(-0.65, 6.65)
    ax.axvspan(-5.5, 0, color="#FBF5F0")
    ax.axvline(0, color=NAVY, lw=1.1)
    ax.axhline(4.5, color="#BACBD4", ls="--")
    for i, (name, file, filters) in enumerate(rows):
        p, lo, hi = interval(file, **filters)
        color = TEAL if file.startswith(("muct", "middle")) else ORANGE
        y = 6 - i
        ax.errorbar(
            [p], [y], xerr=[[p - lo], [hi - p]], fmt="o", color=color, lw=2, capsize=4
        )
        style = {
            "transform": ax.get_yaxis_transform(),
            "va": "center",
            "color": NAVY,
            "fontsize": 10.5,
            "weight": "bold" if i < 2 else "normal",
        }
        ax.text(-0.04, y, name, ha="right", **style)
        ax.text(
            1.04, y, f"{p:+.2f}   [{lo:+.2f}, {hi:+.2f}]".replace(".", ","), **style
        )
    ax.set_xticks(range(-4, 7, 2))
    ax.grid(axis="x", alpha=0.20)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Chênh lệch log-TAR (điểm phần trăm)", color=NAVY)
    fig.text(
        0.035,
        0.92,
        "Hiệu chỉnh theo kênh so với WCCN cùng ảnh học",
        weight="bold",
        fontsize=16,
        color=NAVY,
    )
    fig.text(
        0.035,
        0.86,
        "Hai hàng đầu là kiểm định chính. Khoảng 95% từ 2.000 lần lấy mẫu lại theo người kiểm tra.",
        fontsize=10.5,
        color=NAVY,
    )
    fig.savefig(ROOT / "effects.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
