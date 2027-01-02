"""Sensitivity of the locked transfer comparison to unusually similar labels.

This screen sees all labels and their external encoder features. It neither
merges identities nor supplies a fresh test set. The published split stays intact.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import (
    camera_extract,
    camera_scores,
    image_train,
    metric_study,
    transfer_features,
)
from . import channel_transfer as ct
from .channel_conditions import REPORT, row
from .quality_alignment import _unit


def exclude_pairs(mobile, parts, cutoff=0.8):
    """Remove both labels of each flagged pair. Never infer a person's identity."""
    if mobile.ndim != 3 or mobile.shape[1] != 10:
        raise ValueError("Expected ten views per label")
    all_ids = np.concatenate(parts)
    if not np.array_equal(np.sort(all_ids), np.arange(len(mobile))):
        raise ValueError("Expected a partition of the label rows")
    x = _unit(mobile)
    centers = _unit(x.mean(1))
    i, j = np.triu_indices(len(x), 1)
    similarity = (centers @ centers.T)[i, j]
    flagged = similarity > cutoff
    remove = np.union1d(i[flagged], j[flagged])
    keep = tuple(ix[~np.isin(ix, remove)] for ix in parts)
    if any(len(ix) < 2 for ix in keep):
        raise ValueError("Too few labels after exclusion")
    cross = x[i[flagged]] @ x[j[flagged]].transpose(0, 2, 1)
    meta = {
        "threshold": cutoff,
        "pairs": len(i),
        "flagged": int(flagged.sum()),
        "maximum": similarity.max(),
        "next": similarity[~flagged].max(),
        "cross_median": np.median(cross) if cross.size else "",
        "cross_over_half": int((cross > 0.5).sum()),
        "fit": len(keep[0]),
        "validation": len(keep[1]),
        "test": len(keep[2]),
    }
    return keep, meta


def screen(runs, panel):
    if panel == "muct":
        x = camera_extract.checked(runs / "multiview/muct", "mobile")
        mobile = x.reshape(len(x), 10, 512)
    elif panel == "fei":
        source = runs / "quality/fei/mobile.npy"
        meta = json.loads((REPORT / "input/fei.json").read_text())
        if image_train.sha(source) != meta["mobile_sha256"]:
            raise ValueError("Unexpected FEI mobile cache")
        mobile = np.load(source, allow_pickle=False)[:, :10]
    else:
        raise ValueError("Unknown panel")
    if not np.allclose(np.linalg.norm(mobile, axis=-1), 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit vectors")
    return exclude_pairs(mobile, ct.split(panel))


def _inputs(runs, panel, seed):
    record = row(REPORT / "layers/audit.csv", panel=panel, seed=seed)
    path = runs / f"quality/layers/{panel}-{seed}.npz"
    if image_train.sha(path) != record["features"]:
        raise ValueError("Unexpected layer features")
    return ct.features(runs, panel, seed)


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    seen = set()
    audit, points, effects = [], [], []
    for panel in ("muct", "fei"):
        (fit, val, test), meta = screen(runs, panel)
        pixels = transfer_features._crops(runs, panel)
        before = len(seen)
        seen.update(hashlib.sha256(rgb).digest() for person in pixels for rgb in person)
        unique = len(seen) - before
        if unique != len(pixels) * 10:
            raise ValueError("Repeated aligned RGB crops")
        audit.append({"panel": panel, "unique_crops": unique, **meta})
        data = {s: _inputs(runs, panel, s) for s in image_train.SEEDS}
        w = camera_scores._draws(len(val), len(test), 2000, 8103, 5)[1]
        mask = ct.layout(panel, None)[2]
        draws = {}
        for method in ct.PRIMARY:
            records, models = ct.select_owners(panel, data, None, method, fit, val)
            values = []
            for r in records:
                if not r["selected"]:
                    continue
                seed = r["seed"]
                z, u = data[seed]
                x = models[seed].encode(z[test, 0], u[test, 0], r["strength"])
                score = ct.measure(ct.pairs(x, mask), w, r["cut"], r["strict"])
                values.append(score)
                points.append(
                    {
                        "panel": panel,
                        **r,
                        "val_log_tar": r["log_tar"],
                        **dict(zip(ct.MEASURES, score[:, 0], strict=True)),
                    }
                )
            draws[method] = np.stack(values)
            effects.append(
                {"panel": panel, "method": method, **ct.summary(draws[method].mean(0))}
            )
        delta = draws["channel"] - draws["matched"]
        effects.append(
            {
                "panel": panel,
                "method": "channel_minus_matched",
                **ct.summary(delta.mean(0)),
            }
        )
    out.mkdir(parents=True)
    for name, table in (("audit", audit), ("points", points), ("effects", effects)):
        metric_study._save(out / f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
