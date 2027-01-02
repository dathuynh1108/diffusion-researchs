"""Score the frozen reverse-margin heads per MARGIN_PLAN on three panels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_train, image_verify, margin_digi, metric_study, quality_study
from .channel_conditions import row

REPORT = margin_digi.REPORT / "margin"
RNG = {"margin": 9150, "balanced": 7845, "part5": 7847}
GROUPS = {
    "digi": ("reverse", "two", "fixed", "high", "direct", "shuffle"),
    "controls": (
        "reverse_direct",
        "reverse_degree",
        "conditional",
        "reverse_lift",
        "far2",
    ),
    "quality": ("graph", "both"),
}
METHODS = tuple(m for names in GROUPS.values() for m in names)


def _head(runs, seed, method):
    (group,) = (k for k, names in GROUPS.items() if method in names)
    if group == "quality":
        audit = REPORT.parent / "quality/fit/heads.csv"
        folder = "models"
    else:
        audit = REPORT / group / "train.csv"
        folder = "margin-" + group
    expected = row(audit, seed=seed, method=method)
    path = runs / f"quality/{folder}/seed-{seed}/{method}.npz"
    if image_train.sha(path) != expected["sha256"]:
        raise ValueError(f"Unexpected {method} head for seed {seed}")
    return CompactHead.load(path)


def _panel(runs, panel, seed):
    if panel == "margin":
        meta = runs / "quality/margin-images/manifest.json"
        lock = REPORT / "digi/manifest.json"
        if json.loads(meta.read_text()) != json.loads(lock.read_text()):
            raise ValueError("Sixth draw differs from plan")
        base = runs / "quality/margin-fresh"
        audit = REPORT / "digi/vectors.csv"
        layout = (2000, 2000, 5)
    else:
        base = runs / "multiview" / panel
        audit = REPORT.parent / f"camera/{margin_digi.PANELS[panel]}/audit.csv"
        layout = (1000, 1000, 8)
    path = base / f"seed-{seed}.npz"
    record = row(audit, seed=seed)
    ref = row(REPORT.parent / "camera/part4/audit.csv", seed=seed)
    if (
        image_train.sha(path) != record["vectors"]
        or record["checkpoint"] != ref["checkpoint"]
        or image_train.sha(runs / f"graph_full/results/seed-{seed}/A0/final.pt")
        != record["checkpoint"]
    ):
        raise ValueError("Invalid A0 features or checkpoint")
    return metric_study._load(path, layout)


def effects(draws):
    ref = np.array(draws["reverse"])
    if ref.shape != (len(image_train.SEEDS), 1001):
        raise ValueError("Expected four seeds and 1,000 paired bootstrap draws")
    for method in METHODS:
        alt = np.array(draws[method])
        if alt.shape != ref.shape or not np.isfinite(alt).all():
            raise ValueError("Incomplete contrast")
        delta = ref - alt
        estimate = alt.mean(0)
        contrast = quality_study.contrast(f"reverse-{method}", delta.mean(0))
        yield {
            "method": method,
            "log_tar": estimate[0],
            "lo": contrast["lo"],
            "hi": contrast["hi"],
            "wins_reverse": int((delta[:, 0] > 0).sum()),
            "comparison": contrast["comparison"],
            "delta": contrast["delta"],
            "sim_lo": contrast["sim_lo"],
            "sim_hi": contrast["sim_hi"],
        }


def run(runs, panel, out):
    if out.exists():
        raise FileExistsError(out)
    points = []
    areas = {m: [] for m in METHODS}
    for seed in image_train.SEEDS:
        val, test = _panel(runs, panel, seed)
        draws = image_verify._draws(len(val), len(test), 1000, RNG[panel], val.shape[1])
        for method in METHODS:
            h = _head(runs, seed, method)
            rates, area = quality_study.measure(h.encode(val), h.encode(test), draws)
            points.append({"panel": panel, "seed": seed, "method": method, **rates})
            areas[method].append(area)
            print(panel, seed, method, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        metric_study._save(path / "points.csv", points)
        metric_study._save(path / "effects.csv", list(effects(areas)))
        path.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", choices=tuple(RNG), required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
