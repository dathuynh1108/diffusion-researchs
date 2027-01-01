"""Rebuild the performance and risk plot from aggregate bootstrap intervals."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
PANEL = (("mirror", "Năm ảnh", "#146D77", "o"), ("part5", "Phần 5", "#A94719", "s"))
ROWS = (
    ("angular", "Không giới hạn"),
    ("quartile", "Sàn phân vị 25%"),
    ("median", "Sàn trung vị"),
    ("cosine", "Gộp thường"),
)
INK = "#193449"


def intervals(panel):
    with (ROOT / "limit" / panel / "effects.csv").open() as f:
        return {
            r["comparison"]: [float(r[k]) * 100 for k in ("delta", "lo", "hi")]
            for r in csv.DictReader(f)
        }


def plot():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.75), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.975, bottom=0.20, top=0.74, wspace=0.23)
    fig.text(
        0.025,
        0.916,
        "Mức tăng nhận đúng và nguy cơ nhận nhầm",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.025,
        0.851,
        "Đối chiếu trên hai tập DigiFace  •  4 seed  •  khoảng bootstrap 95% theo danh tính",
        color="#476376",
    )
    for j, ax in enumerate(axes):
        ax.set_yticks(range(4), [label for _, label in ROWS])
        ax.set_ylim(3.5, -0.5)
        ax.set_title(
            ("Chênh log-TAR so với gộp thường", "FMR khi cả hai ảnh ít đồng thuận")[j],
            loc="left",
            weight="bold",
            fontsize=12,
            pad=12,
        )
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ","))
        )
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e2e9ec")
        ax.set_axisbelow(True)
        ax.axvline(0 if not j else 0.1, ls="--", lw=1.3, color="#647885")
        ax.set_xlabel(
            ("Điểm phần trăm", "Phần trăm  ·  đường đứt tại 0,1%")[j], labelpad=10
        )
        for k, (name, label, color, marker) in enumerate(PANEL):
            data = intervals(name)
            for idx, (method, _) in enumerate(ROWS):
                if not j and method == "cosine":
                    a = l = h = 0
                else:
                    key = method + ("_both_low_fmr" if j else "-cosine")
                    a, l, h = data[key]
                ax.errorbar(
                    a,
                    idx + (k - 0.5) * 0.29,
                    xerr=[[a - l], [h - a]],
                    fmt=marker,
                    color=color,
                    capsize=3,
                    ms=6,
                    elinewidth=1.6,
                    label=label if not idx else None,
                )
    axes[1].legend(
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.32),
        handletextpad=0.2,
    )
    fig.savefig(ROOT / "risk.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
