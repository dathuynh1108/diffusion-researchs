"""Rebuild the pilot chart from aggregates. Pass --run to refresh the trajectory."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
COLORS = {"A0": "#293f56", "Cosine": "#ab5429", "Residual": "#00756d"}
MUTED, GRID = "#54687d", "#dce4eb"


def trajectory(run):
    for name in COLORS:
        for epoch in range(1, 31):
            path = run / name / "seed-42" / f"epoch-{epoch:04}.json"
            r = json.loads(path.read_text(encoding="utf-8"))
            t, v = r["train"], r["validation"]
            point = v["operating_points"][0]
            if r["epoch"] != epoch or point["target_far"] != 0.001:
                raise ValueError("Unexpected run or target")
            yield {
                "method": name,
                "seed": 42,
                "epoch": epoch,
                "tar": point["val"]["tar"],
                "eer": v["val"]["eer"],
                "seconds": 19200 / t["images_per_second"],
                "skipped": round(150 * t["amp_skip_rate"]),
                **{
                    k: t.get(k)
                    for k in (
                        "lr",
                        "beta",
                        "arcface",
                        "auxiliary",
                        "positive_gain",
                        "weighted_pairs",
                        "effective_pairs",
                        "grad_norm",
                        "grad_clip_rate",
                    )
                },
            }


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chart():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": COLORS["A0"],
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1.23, 1]})
    fig.subplots_adjust(left=0.065, right=0.955, top=0.735, bottom=0.216, wspace=0.57)
    fig.text(
        0.038, 0.91, "Residual diffusion and cosine-only weighting", fontsize=19, weight="bold"
    )
    fig.text(
        0.039,
        0.847,
        "DigiFace pilot    /    30 epochs    /    Seed 42    /    Verification at a calibration FAR of 0.1%",
        color=MUTED,
        fontsize=11,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    rows = read("trajectory.csv")
    baseline = {int(r["epoch"]): float(r["tar"]) for r in rows if r["method"] == "A0"}
    a.axhline(0, color=COLORS["A0"], lw=1)
    for m in ("Cosine", "Residual"):
        sub = [r for r in rows if r["method"] == m]
        a.plot(
            [int(r["epoch"]) for r in sub],
            [100 * (float(r["tar"]) - baseline[int(r["epoch"])]) for r in sub],
            color=COLORS[m],
            lw=1.7,
            marker="o",
            markersize=3.1,
            label=m,
            ls="--" if m == "Cosine" else "-",
        )
    a.set_title(
        "Development TAR vs. A0 (percentage points)",
        loc="left",
        weight="bold",
        pad=16,
        color=COLORS["A0"],
    )
    a.set_xlabel("Scheduled epoch", labelpad=8, color=MUTED)
    a.grid(axis="y", color=GRID)
    a.set_xlim(1, 30)
    a.set_xticks([1, 5, 10, 15, 20, 25, 30])
    a.set_ylim(-5, 5)
    a.legend(frameon=False, loc="upper right")
    b.set_title(
        "Test TAR difference (percentage points)",
        loc="left",
        weight="bold",
        pad=16,
        color=COLORS["A0"],
    )
    b.grid(axis="x", color=GRID)
    b.axvline(0, color=COLORS["A0"], lw=1)
    effects = [r for r in read("benchmark_contrasts.csv") if r["metric"] == "tar"]
    b.set_yticks(range(3), [r["method"] + " − " + r["control"] for r in effects])
    b.set_ylim(2.54, -0.58)
    b.set_xlabel("Paired 95% interval", labelpad=8, color=MUTED)
    b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for i, r in enumerate(effects):
        low, mid, high = (100 * float(r[k]) for k in ("ci95_low", "delta", "ci95_high"))
        color = COLORS[r["method"]]
        b.plot([low, high], [i, i], lw=3, color=color, solid_capstyle="round")
        b.scatter([mid], [i], s=80, facecolor="white", edgecolor=color, lw=2, zorder=4)
        b.text(
            mid,
            i - 0.16,
            f"{mid:+.3f}",
            ha="center",
            va="bottom",
            color=color,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    b.margins(x=0.12)
    fig.text(
        0.039,
        0.065,
        "Left  ·  300 development identities.      Right  ·  500 calibration and 500 test identities. Intervals describe identity variation at a single training seed.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.savefig(ROOT / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.run:
        records = list(trajectory(args.run))
        with (ROOT / "trajectory.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    chart()
