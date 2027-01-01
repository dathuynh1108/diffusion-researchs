"""Post-hoc full-width check and paired decisions on the balanced DigiFace panels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import balanced_scores as bs
from . import balanced_study, image_train, image_verify, metric_head, metric_study

PAIRS = (
    ("full", "raw"),
    ("full", "center"),
    ("full", "within"),
    ("graph", "full"),
    ("graph", "raw"),
)


def _heads(original, seed):
    x = np.load(original / "fit" / f"seed-{seed}.npy", allow_pickle=False)
    if x.shape != (1400, 32, 512):
        raise ValueError("Expected the original training views")
    fitted = metric_head.fit([x])
    # Use the original axes for full-width WCCN. Centering does not change width.
    z = x.astype(float)
    z /= np.linalg.norm(z, axis=2, keepdims=True)
    eye = np.eye(x.shape[2])
    center = fitted["full"].offset
    w = metric_head._unit_trace(metric_head._within(z))
    return {
        "raw": None,
        "center": metric_head.CompactHead(eye, center),
        "within": metric_head._head(eye, w, center),
        "full": fitted["full"],
        "graph": fitted["graph"],
    }


def _compare(name, results):
    for left, right in PAIRS:
        delta = np.stack(results[left]) - np.stack(results[right])
        mean = delta.mean(axis=0)
        yield {
            "panel": name,
            "left": left,
            "right": right,
            "log_delta": mean[0],
            **balanced_study._interval(mean),
            "positive": int((delta[:, 0] > 0).sum()),
        }


def _decisions(name, accepts):
    before, after = np.stack(accepts["full"]), np.stack(accepts["graph"])
    for stratum, mask in (
        ("same", bs.SAME),
        ("cross", ~bs.SAME),
        ("all", np.ones(28, dtype=bool)),
    ):
        a, b = before[:, :, mask], after[:, :, mask]
        for seed, x, y in zip(image_train.SEEDS, a, b, strict=True):
            yield {
                "panel": name,
                "seed": seed,
                "stratum": stratum,
                "pairs": x.size,
                "both_accept": int((x & y).sum()),
                "lost": int((x & ~y).sum()),
                "gained": int((~x & y).sum()),
                "both_reject": int((~x & ~y).sum()),
            }


def _panel(original, work, sample, reps, rng, heads):
    _, weights = image_verify._draws(1000, 1000, reps, rng, 8)
    results, accepts, points = {}, {"full": [], "graph": []}, []
    for seed, models in heads.items():
        _, x = balanced_study._panel(original, work, seed, sample)
        for key, head in models.items():
            z = x if head is None else head.encode(x)
            # Test-only ROC ranks at equal impostor budget, no deployed threshold.
            result = bs.measure(z, weights)
            results.setdefault(key, []).append(bs.mix(result["log"], bs.CROSS_FRACTION))
            points.append(balanced_study._point(seed, key, sample, result))
            if key in accepts:
                unit = image_verify._panel(z, 8)
                scores = (unit @ unit.swapaxes(1, 2))[:, bs.LEFT, bs.RIGHT]
                passed = scores > result["threshold"][0]
                if not np.isclose(passed.mean(), points[-1]["tar_all"]):
                    raise ArithmeticError("Acceptance counts disagree")
                accepts[key].append(passed)
        print(sample, seed, flush=True)
    return points, list(_compare(sample, results)), list(_decisions(sample, accepts))


def run(original, work, out):
    if out.exists():
        raise FileExistsError(out)
    heads = {seed: _heads(original, seed) for seed in image_train.SEEDS}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        a = _panel(original, work, "balanced", 1000, 7845, heads)
        b = _panel(original, work, "part5", 2000, 7847, heads)
        for name, left, right in zip(
            ("points", "contrasts", "decisions"), a, b, strict=True
        ):
            metric_study._save(stage / f"{name}.csv", left + right)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
