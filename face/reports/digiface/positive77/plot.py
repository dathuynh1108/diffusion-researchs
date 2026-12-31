"""Plot the fixed comparisons. Optionally refresh scalar training logs from a local run."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#223a50", "#4b6377", "#dce4ec"
COLORS = {
    "A0": INK,
    "Cosine": "#3869a8",
    "Residual": "#ab4d32",
    "Degree": "#7a56a5",
    "Pooled": "#00776c",
}
CONTRASTS = [
    ("Residual", "Degree"),
    ("Pooled", "Cosine"),
    ("Residual", "Cosine"),
    ("Residual", "A0"),
    ("Degree", "A0"),
    ("Cosine", "A0"),
    ("Pooled", "A0"),
]


def read(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def trajectory(root):
    for name in COLORS:
        for epoch in range(1, 78):
            path = root / name / "seed-43" / f"epoch-{epoch:04}.json"
            rec = json.loads(path.read_text(encoding="utf-8"))
            t, v = rec["train"], rec["validation"]
            point = v["operating_points"][0]
            lr = 0.025 * (1 + math.cos(math.pi * (epoch - 1) / 77))
            if rec["epoch"] != epoch or point["target_far"] != 0.001 or abs(t["lr"] - lr) > 1e-12:
                raise ValueError(f"Unexpected record in {path}")
            if not all(math.isfinite(x) for x in t.values()) or t.get("no_valid_batch", 0):
                raise ValueError(f"Inspect training stability in {path}")
            yield {
                "method": name,
                "seed": 43,
                "epoch": epoch,
                "tar": point["val"]["tar"],
                "eer": v["val"]["eer"],
                "seconds": 19200 / t["images_per_second"],
                "skips": round(150 * t["amp_skip_rate"]),
                "clipped": round(150 * t["grad_clip_rate"]),
                **{
                    key: t.get(key)
                    for key in (
                        "lr",
                        "beta",
                        "arcface",
                        "auxiliary",
                        "positive_gain",
                        "effective_pairs",
                        "weighted_pairs",
                        "grad_norm",
                    )
                },
            }


def style(ax, horizontal=True):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color=GRID, lw=0.8)


def comparison():
    tables = {}
    for panel in ("confirm", "prior"):
        rows = read(panel + "_contrasts.csv")
        tables[panel] = {
            (r["method"], r["control"]): tuple(
                100 * float(r[k]) for k in ("delta", "simultaneous95_low", "simultaneous95_high")
            )
            for r in rows
            if r["metric"] == "tar"
        }
        if set(tables[panel]) != set(CONTRASTS):
            raise ValueError("Missing contrast")
    limit = max(abs(v) for panel in tables.values() for values in panel.values() for v in values)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.6))
    fig.subplots_adjust(left=0.167, right=0.975, top=0.735, bottom=0.208, wspace=0.17)
    fig.text(
        0.036,
        0.915,
        "Does the choice of positive pairs improve verification?",
        size=18,
        weight="bold",
    )
    fig.text(
        0.037,
        0.854,
        "DigiFace   /   77 epochs   /   Seed 43   /   Change in test TAR at 0.1% calibration FAR, in percentage points",
        color=MUTED,
        size=11,
    )
    for ax, panel, title in zip(
        axs,
        ("confirm", "prior"),
        ("Reserved panel   ·   1,000 test identities", "Prior panel   ·   500 test identities"),
        strict=True,
    ):
        style(ax)
        ax.axvline(0, color=INK, lw=1)
        ax.axhline(2.5, color=GRID, lw=1.25)
        ax.set_xlim(-1.10 * limit, 1.10 * limit)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
        ax.set_ylim(6.48, -0.68)
        ax.set_yticks(range(7), [f"{a} − {b}" for a, b in CONTRASTS] if panel == "confirm" else [])
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=15, color=INK)
        for i, pair in enumerate(CONTRASTS):
            mid, lo, hi = tables[panel][pair]
            color = COLORS[pair[0]]
            ax.plot([lo, hi], [i, i], lw=2.5, color=color, solid_capstyle="round")
            ax.scatter(
                [mid],
                [i],
                s=46,
                facecolor=color if lo * hi > 0 else "white",
                edgecolor=color,
                lw=1.7,
                zorder=4,
            )
            ax.text(
                mid,
                i - 0.14,
                f"{mid:+.3f}",
                ha="center",
                va="bottom",
                color=color,
                size=9.5,
                weight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 0.45},
            )
    fig.text(
        0.037,
        0.086,
        "Positive values favor the first model. Bars show simultaneous 95% intervals over seven comparisons within each panel.",
        color=MUTED,
    )
    fig.text(
        0.037,
        0.046,
        "Intervals cover identity sampling at one training seed. A filled dot marks an interval excluding zero.",
        color=MUTED,
    )
    fig.savefig(HERE / "comparison.png", dpi=140)
    plt.close(fig)


def score_shift():
    rows = {r["method"]: r for r in read("confirm_score_shift.csv")}
    names = ["Residual", "Pooled", "Degree", "Cosine"]

    def difference(key, scale=1):
        return np.array([(float(rows[m][key]) - float(rows["A0"][key])) * scale for m in names])

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 6))
    fig.subplots_adjust(left=0.105, right=0.957, top=0.71, bottom=0.255, wspace=0.34)
    fig.text(0.037, 0.905, "Where the apparent gains went", size=19, weight="bold")
    fig.text(
        0.038,
        0.845,
        "Reserved DigiFace panel   /   Differences from ArcFace   /   45,000 genuine and 49,950,000 impostor pairs   /   Seed 43",
        color=MUTED,
        size=11,
    )
    labels = ["Genuine pairs, 10th percentile", "Impostors, 0.1% cutoff"]
    colors = ["#00776c", "#ab4d32"]
    for ax in (a, b):
        style(ax)
        ax.set_yticks(np.arange(4), names)
        ax.set_ylim(3.54, -0.54)
        ax.axvline(0, lw=1, color=INK)
    a.set_title("Change in cosine score", loc="left", fontsize=12, weight="bold", pad=12, color=INK)
    b.set_title(
        "Change in genuine pairs accepted",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=12,
        color=INK,
    )
    for j, key in enumerate(("genuine_p10", "impostor_boundary")):
        y = np.arange(4) + (j - 0.5) * 0.31
        scores = difference(key)
        a.barh(y, scores, 0.24, color=colors[j], label=labels[j])
        for x, pos in zip(scores, y, strict=True):
            a.text(x + 0.00019, pos, f"{x:.4f}", va="center", fontsize=9, color=colors[j])
    a.set_xlim(0, 0.011)
    a.set_xticks([0, 0.003, 0.006, 0.009])
    for j, (values, label, color) in enumerate(
        [
            (difference("at_a0_true_accepts"), "ArcFace cutoff", "#9cadbf"),
            (difference("calibrated_true_accepts"), "Calibrated", "#3869a8"),
            (difference("at_equal_budget_tar", 45000), "Equal FA count¹", "#00776c"),
        ]
    ):
        y = np.arange(4) + (j - 1) * 0.205
        b.barh(y, values, 0.169, color=color, label=label)
        for x, pos in zip(values, y, strict=True):
            right = x >= 0
            b.text(
                x + (8 if right else -8),
                pos,
                f"{x:+.0f}",
                va="center",
                ha="left" if right else "right",
                color=INK,
                fontsize=9,
            )
    b.set_xlim(-242, 408)
    b.set_xticks([-200, -100, 0, 100, 200, 300, 400])
    for ax, columns in ((a, 2), (b, 3)):
        ax.legend(
            frameon=False,
            bbox_to_anchor=(0.5, -0.115),
            loc="upper center",
            ncol=columns,
            fontsize=9.2,
            columnspacing=1.3,
            handlelength=1.55,
        )
    fig.text(
        0.037,
        0.048,
        "¹ Same budget of 49,950 false accepts on the test ROC. Calibrated rates use separate identities for each model’s threshold. Scores are model-dependent.",
        color=MUTED,
        size=9.3,
    )
    fig.savefig(HERE / "score_shift.png", dpi=140)
    plt.close(fig)


def development():
    rows = read("trajectory.csv")
    y = {m: np.array([100 * float(r["tar"]) for r in rows if r["method"] == m]) for m in COLORS}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.175, wspace=0.1, hspace=0.4)
    fig.text(0.037, 0.916, "Development TAR relative to ArcFace", size=18, weight="bold")
    fig.text(
        0.038,
        0.855,
        "300 development identities   /   Change in percentage points   /   Positive values favor the named arm",
        size=11,
        color=MUTED,
    )
    x = np.arange(1, 78)
    for ax, m in zip(axes.ravel(), list(COLORS)[1:], strict=True):
        style(ax, False)
        diff = y[m] - y["A0"]
        ax.axhline(0, color=MUTED, lw=0.85)
        ax.plot(x, diff, lw=1.2, color=COLORS[m], alpha=0.32)
        ax.plot(x[4:], np.convolve(diff, np.ones(5) / 5, mode="valid"), color=COLORS[m], lw=2)
        ax.set_title(m, loc="left", color=COLORS[m], size=12, weight="bold")
        ax.set_xlim(1, 77)
        ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 77])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.text(
        0.037,
        0.055,
        "Scheduled epoch. Thin lines are single-epoch differences. Bold lines are trailing five-epoch averages. All arms share epochs 1–2.",
        color=MUTED,
    )
    fig.savefig(HERE / "development.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    if args.run:
        records = list(trajectory(args.run))
        with (HERE / "trajectory.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    mpl.rcParams.update({"text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    comparison()
    score_shift()
    development()
