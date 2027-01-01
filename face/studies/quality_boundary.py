"""Calibration-only agreement stratification of MUCT and CFP verification.

Each image enters the pooled agreement quantile once. A low pair contains at
least one image strictly below that quantile. Both score rules share flags but
each has its own pooled calibration threshold at FMR 0.001. Stratum-specific
tail scores are descriptive and are never used to make acceptance decisions.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_cfp,
    metric_study,
    quality_cfp_alignment,
    quality_fusion,
    quality_muct,
)


@dataclass(frozen=True)
class Panel:
    """Pair scores [left owner, right owner, left slot × right slot]."""

    left: np.ndarray
    right: np.ndarray
    cosine: np.ndarray
    inverse: np.ndarray

    def __post_init__(self):
        n = len(self.left)
        if (
            n < 2
            or len(self.right) != n
            or any(
                r.ndim != 2
                or not r.shape[1]
                or not np.isfinite(r).all()
                or np.any(r <= 0)
                for r in (self.left, self.right)
            )
        ):
            raise ValueError(
                "Expected positive per-image agreement on two aligned sides"
            )
        shape = (n, n, self.left.shape[1] * self.right.shape[1])
        if any(
            s.shape != shape or not np.isfinite(s).all()
            for s in (self.cosine, self.inverse)
        ):
            raise ValueError("Scores must cover every pair of slots and owners")

    def agreements(self):
        return np.concatenate((self.left.ravel(), self.right.ravel()))

    def low(self, floor):
        mask = (self.left[:, None, :, None] < floor) | (
            self.right[None, :, None, :] < floor
        )
        return mask.reshape(self.cosine.shape)


def _tail(neg):
    """First excluded negative and mean score in the top floor(n / 1000)."""
    if not len(neg):
        return "", ""
    k = len(neg) // 1000
    i = len(neg) - k - 1
    ordered = np.partition(neg, i)
    return ordered[i], ordered[i + 1 :].mean() if k else ""


def _distribution(x, floor):
    q = np.quantile(x, [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    return {
        "images": x.size,
        "low_images": int((x < floor).sum()),
        "mean": x.mean(),
        "sd": x.std(),
        **dict(zip(("q01", "q10", "q25", "q50", "q75", "q90", "q99"), q, strict=True)),
    }


def summarize(dataset, ensemble, roles, calibration, test):
    """Return only counts, operating points, and agreement distributions."""
    floor = np.quantile(calibration.agreements(), 0.10)
    cal_neg = ~np.eye(len(calibration.left), dtype=bool)
    rates, dist = [], []
    for split, panel in (("cal", calibration), ("test", test)):
        common = {
            "dataset": dataset,
            "ensemble": ensemble,
            "split": split,
            "cal_q10": floor,
        }
        for role, values in zip(
            (*roles, "all"), (panel.left, panel.right, panel.agreements()), strict=True
        ):
            dist.append({**common, "role": role, **_distribution(values, floor)})

        low = panel.low(floor)
        genuine = np.eye(len(low), dtype=bool)[:, :, None]
        for method in ("cosine", "inverse"):
            cut, _ = _tail(getattr(calibration, method)[cal_neg].ravel())
            scores = getattr(panel, method)
            for group, mask in (
                ("low", low),
                ("other", ~low),
                ("all", np.ones_like(low)),
            ):
                pos, neg = scores[mask & genuine], scores[mask & ~genuine]
                tp, fa = int((pos > cut).sum()), int((neg > cut).sum())
                boundary, top_mean = _tail(neg)
                rates.append(
                    {
                        **common,
                        "method": method,
                        "stratum": group,
                        "cal_threshold": cut,
                        "genuine": len(pos),
                        "tp": tp,
                        "tar": tp / len(pos) if len(pos) else "",
                        "impostors": len(neg),
                        "fa": fa,
                        "fmr": fa / len(neg) if len(neg) else "",
                        "stratum_cut_1000": boundary,
                        "neg_top_mean_1000": top_mean,
                    }
                )
    return rates, dist


def _cfp(cnn, vit, rotation):
    scores = quality_cfp_alignment._scores(cnn, vit, rotation)
    unit = quality_cfp_alignment.unit
    r = np.linalg.norm((unit(cnn) + unit(vit) @ rotation) / 2, axis=-1)
    return Panel(
        r[:, 10:],
        r[:, :10],
        scores["aligned"].transpose(1, 2, 0),
        scores[quality_cfp_alignment.DIAGNOSTIC].transpose(1, 2, 0),
    )


def _muct(c, r):
    n = len(c)
    radii = r.reshape(n, 2, 5)
    return Panel(
        radii[:, 0],
        radii[:, 1],
        camera_scores._scores((c / r).reshape(n, 2, 5, -1)),
        quality_muct._dot((c / r**2).reshape(n, 2, 5, -1)),
    )


def run(runs: Path, lfw: Path, cfp: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rotation, _ = quality_cfp_alignment._rotation(metric_cfp.training(lfw))
    panels = metric_cfp.load(cfp)
    x, y = panels["cnn"], panels["vit"]
    if not np.array_equal(x.yaw, y.yaw):
        raise ValueError("Mismatched CFP metadata")
    cal, _, check = np.split(np.arange(len(x.z)), 3)
    rates, dist = summarize(
        "cfp",
        "raw2",
        ("profile", "frontal"),
        _cfp(x.z[cal], y.z[cal], rotation),
        _cfp(x.z[check], y.z[check], rotation),
    )

    xs = []
    for seed in image_train.SEEDS:
        z = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        xs.append(z.reshape(len(z), 10, -1))
    cal, check = camera_scores.split(np.arange(len(xs[0])))
    for key in ("raw", "graph"):
        rotations = np.load(
            runs / "quality" / "maps" / f"{key}.npy", allow_pickle=False
        )
        c, r = quality_fusion.consensus(
            quality_fusion._encode(runs, xs, key), rotations
        )
        rows, distribution = summarize(
            "muct",
            key + "4",
            ("first_light", "last_light"),
            _muct(c[cal], r[cal]),
            _muct(c[check], r[check]),
        )
        rates.extend(rows)
        dist.extend(distribution)

    out.mkdir(parents=True)
    metric_study._save(out / "rates.csv", rates)
    metric_study._save(out / "agreement.csv", dist)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "lfw", "cfp", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
