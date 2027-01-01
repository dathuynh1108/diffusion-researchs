"""Render only the paired effects, using the saved fractional rates."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DARK = "#183952"
TEAL = "#027461"
RUST = "#A3421D"


def effect(file, keys, fields=("log_tar", "log_tar_low", "log_tar_high")):
    with (ROOT / file).open() as source:
        (row,) = (
            r for r in csv.DictReader(source) if all(r[k] == v for k, v in keys.items())
        )
    return 100 * np.array([float(row[k]) for k in fields])


def plot():
    def base(p, mode):
        return effect("transfer/effects.csv", {"mode": mode, "panel": p, "rhs": "wccn"})

    rows = [
        ("Hai bộ ánh sáng  ·  1 lượt", base("ends", "one")),
        ("Thêm bộ thứ ba  ·  1 lượt", base("middle", "one")),
        ("Hai bộ ánh sáng  ·  2 lượt", base("ends", "two")),
        ("Thêm bộ thứ ba  ·  2 lượt", base("middle", "two")),
        (
            "MobileFaceNet  ·  ảnh 16 × 16",
            effect("mobile/effects.csv", {"resolution": "16"}),
        ),
        (
            "DigiFace  ·  chọn lại hệ số",
            effect(
                "digiface/effects.csv",
                {"comparison": "augmented_tuned-wccn_tuned"},
                ("delta", "lo", "hi"),
            ),
        ),
    ]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "text.color": DARK, "xtick.color": DARK}
    )
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    fig.subplots_adjust(left=0.355, right=0.818, top=0.776, bottom=0.213)
    fig.text(
        0.032,
        0.899,
        "Mức tăng log-TAR khi thêm ảnh lật vào tập học",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.033,
        0.833,
        "So với WCCN 512 chiều  ·  cùng số lượt suy luận  ·  điểm phần trăm và khoảng 95%",
        fontsize=11,
    )
    ax.set_xlim(-1, 5)
    ax.set_ylim(-0.58, 5.55)
    ax.set_yticks([])
    ax.set_xticks(range(-1, 6))
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", color="#D5E2E6", lw=0.7)
    ax.axvline(0, color=DARK, lw=1)
    ax.axhline(1.5, color="#BCCAD1", lw=0.8, xmin=0, xmax=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (caption, (x, l, h)) in enumerate(rows):
        y = 5 - i
        color = TEAL if i < 4 else RUST
        ax.text(
            -0.69,
            y,
            caption,
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=11,
        )
        ax.errorbar(
            x,
            y,
            xerr=[[x - l], [h - x]],
            fmt="o",
            color=color,
            capsize=4,
            lw=2.25,
            ms=7,
        )
        ax.text(
            1.025,
            y,
            f"{x:+.2f}".replace(".", ","),
            color=color,
            weight="bold",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=12,
        )
    fig.text(
        0.033,
        0.073,
        "Bốn hàng đầu dùng A0 trên MUCT. Hai phép thử cuối dùng ảnh giảm độ phân giải nhân tạo hoặc miền khác.",
        fontsize=9,
    )
    fig.savefig(ROOT / "effects.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
