"""Draw the paired contrasts from the aggregate tables alone."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent


def _row(path, **filters):
    with (ROOT / path).open(encoding="utf-8") as stream:
        (row,) = (
            r
            for r in csv.DictReader(stream)
            if all(r[k] == v for k, v in filters.items())
        )
    return [100 * float(row[k]) for k in ("mean", "lo", "hi")]


def _number(x):
    return f"{x:+.3f}".replace(".", ",").replace("-", "−")


def plot():
    ink = "#15314b"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.subplots_adjust(left=0.132, right=0.98, wspace=0.52, bottom=0.205, top=0.68)
    fig.text(
        0.025,
        0.91,
        "Xác minh khuôn mặt với vector 128 chiều",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.025,
        0.833,
        "DigiFace-1M    /    iResNet-18    /    4 seed    /    Chênh lệch tính bằng điểm phần trăm",
        fontsize=11,
        color="#425868",
    )
    for ax, title in zip(
        (left, right),
        ("A    Log-TAR so với ArcFace 512", "B    TAR so với WCCN 128"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=14, color=ink)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-0.62, 3.62)
        ax.set_xlim(-0.35, 0.98)
        ax.axvline(0, color="#83919e", lw=1)
        ax.set_xticks([-0.25, 0, 0.25, 0.5, 0.75])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
        )
        ax.grid(axis="x", color="#e2e9ee", zorder=0)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=ink)
    left.set_yticks(
        [3, 2, 1, 0], ["400 người mới", "Phần 4", "5 ảnh · tập 1", "5 ảnh · tập 2"]
    )
    right.set_yticks(
        [3, 2, 1, 0],
        [
            "Khác khối · mới",
            "Cùng khối · mới",
            "Khác khối · phần 4",
            "Cùng khối · phần 4",
        ],
    )
    for i, panel in enumerate(("fresh", "main", "five", "reserve")):
        a = _row(f"{panel}/contrasts.csv", left="graph", right="raw", metric="log_tar")
        b = _row(
            "interaction.csv",
            panel="fresh" if i < 2 else "main",
            right="wccn",
            metric="cross" if i % 2 == 0 else "same",
        )
        for ax, (mean, lo, hi) in ((left, a), (right, b)):
            color = "#006c70" if mean > 0 else "#b03e24"
            ax.plot([lo, hi], [3 - i] * 2, color=color, lw=2.7)
            ax.plot(mean, 3 - i, "o", color=color, ms=7)
            ax.text(
                hi + 0.04,
                3 - i,
                _number(mean),
                va="center",
                fontsize=10,
                weight="bold",
                color=color,
            )
    fig.text(
        0.025,
        0.053,
        "Khoảng 95% từng hiệu, lấy mẫu lại theo người. A dùng ROC ở FMR 0,01–0,1%. B dùng ngưỡng hiệu chỉnh ở FMR 0,1%.",
        fontsize=10,
        color="#425868",
    )
    fig.savefig(ROOT / "verification.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
