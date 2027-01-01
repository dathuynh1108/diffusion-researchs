"""Generate the two decision plots using only the paired summaries."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
PANELS = ("main", "five", "reserve")
COLORS = ("#244f81", "#b35424", "#097565")
LABELS = ("Phần 4 · 8 ảnh", "Nhóm 1 · 3 ảnh", "Nhóm 2 · 3 ảnh")
INK = "#1d2a40"


def effects(panel):
    with (ROOT / panel / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        return {
            r["metric"]: tuple(float(r[k]) for k in ("value", "ci95_low", "ci95_high"))
            for r in csv.DictReader(stream)
            if r["seed"] == "mean"
        }


def chart():
    data = [effects(p) for p in PANELS]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0), sharey=True)
    fig.subplots_adjust(wspace=0.25, top=0.77, left=0.17, right=0.965, bottom=0.26)
    for index, (ax, key, scale, goal, title, label) in enumerate(
        zip(
            axes,
            ("auc_full_minus_base", "residual_vs_A3_high"),
            (1, 100),
            (0.01, 0.30),
            ("A   Giá trị dự báo khi thêm KL", "B   Lợi ích của KL khi huấn luyện"),
            ("Δ AUROC dự báo lỗi", "Δ TAR trên nhóm phần dư cao (điểm %)"),
            strict=True,
        )
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, colors=INK)
        ax.set_title(
            title, loc="left", fontweight="bold", color=INK, pad=27, fontsize=12.5
        )
        ax.axvline(0, color="#63748c", lw=1)
        ax.axvline(goal, color="#b2772c", ls="--", lw=1.5)
        ax.text(
            goal,
            1.05,
            f"Mốc +{goal:.2f}".replace(".", ","),
            color="#895313",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=9.5,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e6ee")
        lo, hi = 0, goal
        for j, d in enumerate(data):
            m, l, h = [v * scale for v in d[key]]
            lo = min(l, lo)
            hi = max(h, hi)
            y = 2 - j
            ax.errorbar(
                m,
                y,
                xerr=[[m - l], [h - m]],
                color=COLORS[j],
                lw=2.1,
                fmt="o",
                ms=7,
                capsize=4,
            )
            ax.text(
                m,
                y + 0.17,
                f"{m:+.4f}".replace(".", ","),
                ha="center",
                fontsize=10,
                color=COLORS[j],
            )
        margin = (hi - lo) * 0.16
        ax.set_ylim(-0.5, 2.58)
        ax.set_xlim(lo - margin, hi + margin)
        ax.set_yticks([2, 1, 0], LABELS)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(
            lambda x, _pos, n=(3 if index == 0 else 2): f"{x:.{n}f}".replace(".", ",")
        )
        ax.set_xlabel(label, labelpad=10, color=INK)
    fig.text(
        0.17,
        0.02,
        "Số ảnh ghi bên trái là số ảnh hỗ trợ mỗi người. Hai ảnh xác minh luôn được giữ ngoài đồ thị. Thanh ngang biểu thị khoảng 95%.",
        fontsize=9,
        color="#465771",
    )
    fig.savefig(ROOT / "decision.png", dpi=170, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


if __name__ == "__main__":
    chart()
