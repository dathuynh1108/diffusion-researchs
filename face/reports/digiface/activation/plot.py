"""Draw the figures from the published aggregate tables, without embeddings."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
PANELS = ("main", "five", "reserve")
NAMES = ("Phần 4", "5 ảnh · nhóm 1", "5 ảnh · nhóm 2")
COLORS = ("#195587", "#b34a19", "#08735c")
INK = "#182941"


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def average(rows, **filters):
    data = [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]
    if sorted(r["seed"] for r in data) != ["42", "43", "44", "45"]:
        raise ValueError("Expected four training seeds")
    return mean(float(r["kl4"]) for r in data)


def style(axis, title, direction, pad=15):
    axis.set_title(
        title,
        loc="left",
        fontsize=13,
        pad=pad,
        weight="bold",
        color=INK,
    )
    axis.grid(axis=direction, color="#d8e2ea", lw=0.85)
    axis.tick_params(length=0, pad=7, colors=INK)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.minorticks_off()


def photos():
    history, swaps = read("history.csv"), read("swap.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    fig.subplots_adjust(left=0.083, right=0.972, top=0.86, bottom=0.24, wspace=0.51)
    epochs = (2, 30, 77)
    labels = ("Ảnh học", "Ảnh mới cùng người", "Người phát triển")
    for i, key in enumerate(("seen", "photo", "identity")):
        y = [average(history, group=key, epoch=e) for e in epochs]
        left.plot(
            epochs,
            y,
            color=COLORS[i],
            marker="os^"[i],
            lw=2,
            ms=7,
            label=labels[i],
            ls=("-", "--", "-.")[i],
        )
    left.set_yscale("log")
    left.set_xticks(epochs)
    left.set_ylabel("KL bước bốn (nat)", color=INK)
    left.set_xlabel("Epoch", color=INK)
    left.set_yticks([10.0**n for n in range(-6, 1)])
    left.set_ylim(4e-7, 1)
    style(left, "A   Theo thời điểm học A5v2", "y")
    left.legend(
        loc="upper left",
        bbox_to_anchor=(-0.13, -0.22),
        ncol=3,
        frameon=False,
        handlelength=1.3,
        columnspacing=1.15,
        fontsize=9,
    )
    cells = ("seen", "others", "focal", "photo")
    for i, arm in enumerate(("A0", "A5v2")):
        values = [average(swaps, arm=arm, cell=k) for k in cells]
        y = [3 - k + 0.11 - 0.22 * i for k in range(4)]
        for j, value in enumerate(values):
            right.plot([1, value / values[0]], [y[j]] * 2, color=COLORS[i], lw=1.9)
        right.scatter(
            [v / values[0] for v in values],
            y,
            color=COLORS[i],
            marker="os"[i],
            s=51,
            label=arm,
        )
    right.set_xscale("log")
    right.set_yticks(
        range(4), ["Cả lô", "Chỉ người mốc", "Chỉ 15 người khác", "Không thay"]
    )
    right.set_xticks(
        [1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]
    )
    right.set_xlim(0.87, 175)
    right.set_ylim(-0.46, 3.46)
    right.set_xlabel("Tỷ số KL so với khi không thay ảnh (lần)", color=INK)
    style(right, "B   Thay ảnh ở epoch 77", "x")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    fig.savefig(ROOT / "photos.png", dpi=174, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def verification():
    fig, ax = plt.subplots(figsize=(9.3, 5.1))
    fig.subplots_adjust(left=0.21, right=0.83, bottom=0.23, top=0.83)
    effects = ("on_graph", "on_a5_vs_u", "on_kl")
    for i, panel in enumerate(PANELS):
        values = {
            r["contrast"]: r
            for r in read(f"{panel}/contrasts.csv")
            if r["metric"] == "tar_1000" and r["seed"] == "mean"
        }
        for j, effect in enumerate(effects):
            record = values[effect]
            val, lo, hi = [
                100 * float(record[k]) for k in ("delta", "ci95_low", "ci95_high")
            ]
            y = 2 - j + (1 - i) * 0.235
            ax.errorbar(
                val,
                y,
                xerr=[[val - lo], [hi - val]],
                fmt="os^"[i],
                capsize=4,
                label=NAMES[i] if j == 0 else None,
                color=COLORS[i],
                lw=1.9,
                ms=7,
            )
            ax.text(
                1.025,
                y,
                f"{val:+.5f}".replace(".", ","),
                transform=ax.get_yaxis_transform(),
                color=COLORS[i],
                va="center",
                ha="left",
                fontsize=10,
            )
    ax.axvline(0, color=INK, lw=1.1, zorder=0)
    ax.axvline(0.30, color="#8c572c", ls="--", lw=1.3, zorder=0)
    ax.set_xlim(min(ax.get_xlim()[0], -0.1), max(ax.get_xlim()[1], 0.38))
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks((2, 1, 0), ("A5v2 − ArcFace", "A5v2 − SupCon", "A5v2 − A3"))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.2f}".replace(".", ","))
    ax.set_xlabel("Chênh lệch TAR (điểm phần trăm)", labelpad=9, color=INK)
    ax.text(
        0.30,
        1.025,
        "+0,30",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=10,
        color="#8c572c",
    )
    style(ax, "Bật từ epoch 31  ·  FMR mục tiêu 0,1%  ·  Khoảng ghép 95%", "x", pad=32)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.savefig(ROOT / "verification.png", dpi=174, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    photos()
    verification()
