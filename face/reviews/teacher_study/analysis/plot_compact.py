"""Rebuild compact.png from paired contrasts and aggregate check scores only."""

import csv
from math import isclose
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RULE = "#192e47", "#50667f", "#d7e1ec"
TEAL, ORANGE = "#14666a", "#b45322"
# Different display scales keep the zero line at one fifth of each panel.
STEPS = {64: 3, 128: 1, 256: 0.25}
ROWS = [
    ("vit", "plain", TEAL),
    ("vit", "rank", ORANGE),
    ("cnn", "plain", TEAL),
    ("cnn", "rank", ORANGE),
]
METHODS = {
    "raw": "Gốc 512 chiều",
    "pca": "PCA",
    "two_plain": "Hai bước\na = 0",
    "two_move_plain": "Hai bước\nchia lại, a = 0",
    "uniform_rank": "Chuyển đều\na theo hạng",
    "mix_move_rank": "TB 1–4 bước\nchia lại, a theo hạng",
}


def read(name):
    with (ROOT / "results" / "compact" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def measurements():
    scores = {
        (r["encoder"], int(r["k"]), r["method"]): 100 * float(r["log_tar"])
        for r in read("scores.csv")
        if r["split"] == "check"
    }
    contrasts = read("contrasts.csv")
    effects = {}
    for k, step in STEPS.items():
        for encoder, mode, _ in ROWS:
            lhs, rhs = f"two_move_{mode}", f"two_{mode}"
            (row,) = [
                r
                for r in contrasts
                if (r["encoder"], int(r["k"]), r["lhs"], r["rhs"])
                == (encoder, k, lhs, rhs)
            ]
            effect, low, high = (
                100 * float(row["log_tar_" + key]) for key in ("delta", "low", "high")
            )
            if not isclose(
                effect, scores[encoder, k, lhs] - scores[encoder, k, rhs], abs_tol=1e-10
            ):
                raise ValueError("Paired difference does not match the check scores")
            if not (-step <= low <= effect <= high <= 4 * step):
                raise ValueError("Inspect the plotting range of the paired intervals")
            effects[encoder, k, mode] = effect, low, high
    return effects, scores


def fmt(v):
    return f"{v:+.2f}".replace("-", "−").replace(".", ",")


def main():
    effects, scores = measurements()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig = plt.figure(figsize=(15, 9.1), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    canvas.set_axis_off()

    def label(x, y, text, size=11.5, bold=False, color=INK, align="left"):
        canvas.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            ha=align,
            va="center",
            weight="bold" if bold else "normal",
        )

    label(
        0.035,
        0.946,
        "Thay đổi TAR khi chia lại xác suất quay về ảnh gốc sau hai bước",
        20,
        True,
    )
    label(
        0.035,
        0.886,
        "Học trên LFW   /   Kiểm tra trên 158 người CFP   /   TAR trung bình trên thang log của FMR từ 0,01% đến 0,1%",
        12,
        color=MUTED,
    )
    label(0.035, 0.814, "Chênh lệch so với giữ nguyên xác suất quay về", 13, True)
    label(
        0.965,
        0.814,
        "Điểm phần trăm   /   Khoảng tin cậy 95%   /   Mỗi cột có thang đo riêng",
        11,
        color=MUTED,
        align="right",
    )

    bottom, height = 0.381, 0.353
    for i, (encoder, mode, color) in enumerate(ROWS):
        y = bottom + height * (3.5 - i) / 4
        if i % 2 == 0:
            label(
                0.035,
                y - height / 8,
                encoder.upper() if encoder == "cnn" else "ViT",
                13,
                True,
            )
        label(
            0.089, y, "a = 0" if mode == "plain" else "a theo hạng", 11.4, True, color
        )

    for column, (k, step) in enumerate(STEPS.items()):
        ax = fig.add_axes([0.205 + column * 0.266, bottom, 0.22, height])
        ax.set(xlim=(-step, 4 * step), ylim=(0, 4), yticks=[])
        ticks = [j * step for j in range(-1, 5)]
        ax.set_xticks(
            ticks, [f"{x:g}".replace(".", ",").replace("-", "−") for x in ticks]
        )
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{k} chiều", weight="bold", fontsize=12.5, pad=9)
        ax.grid(axis="x", color="#e8eef5", lw=0.8, zorder=-1)
        ax.axvline(0, color="#8396ad", lw=1.2)
        ax.axhline(2, color=RULE, lw=0.9)
        for i, (encoder, mode, color) in enumerate(ROWS):
            primary = (encoder, k, mode) == ("vit", 128, "plain")
            background = "#e7f4f2" if primary else "white"
            if primary:
                ax.axhspan(3, 4, color=background, zorder=0)
            value, lo, hi = effects[encoder, k, mode]
            y = 3.66 - i
            ax.errorbar(
                value,
                y,
                xerr=[[value - lo], [hi - value]],
                color=color,
                fmt="o" if mode == "plain" else "D",
                markersize=7,
                elinewidth=2.1,
                capsize=4,
                capthick=1.5,
            )
            ax.text(
                0.5,
                y - 0.36,
                f"{fmt(value)}   [{fmt(lo)} đến {fmt(hi)}]",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                fontsize=10.8,
                weight="bold" if primary else "normal",
                color=color,
                bbox={"facecolor": background, "edgecolor": "none", "pad": 1.4},
            )

    label(0.035, 0.301, "TAR trung bình (%) ở 128 chiều so với vector gốc", 13, True)
    for j, (key, caption) in enumerate(METHODS.items()):
        x = 0.181 + 0.139 * j
        label(x, 0.24, caption, 10.9, True, MUTED, "center")
        for y, enc in ((0.178, "vit"), (0.128, "cnn")):
            label(
                x,
                y,
                f"{scores[enc, 128, key]:.2f}".replace(".", ","),
                12,
                align="center",
            )
    label(0.035, 0.178, "ViT", 12, True)
    label(0.035, 0.128, "CNN", 12, True)
    canvas.hlines((0.205, 0.097), 0.035, 0.965, color=RULE, lw=1)
    label(
        0.035,
        0.058,
        "Ô nền xanh là phép so chính. Hệ số điều chuẩn a được đặt theo hạng hoặc bằng 0. Bootstrap ghép theo người 2.000 lần, cố định mô hình.",
        11,
        color=MUTED,
    )
    fig.savefig(ROOT / "compact.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
